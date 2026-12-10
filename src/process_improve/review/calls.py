"""Call a tool of the process-improve registry, and record the call in the review's trace.

The trace is what makes a number in a review "computed": each line is one call, with its id
(``T1``, ``T2``, ...), its input and its output. Each line also holds how the call ended and how
long it took, so a set of traces says which tools a review needs, in what order, and where they fail.

Usage
-----
List the tools, or show one tool's inputs in full::

    python -m process_improve.review list
    python -m process_improve.review spec analyze_experiment

Call a tool. The input is JSON: a file, or a literal string. The call is appended to the trace::

    python -m process_improve.review call trace.jsonl analyze_experiment input.json
    python -m process_improve.review call trace.jsonl doe_knowledge '{"query": "resolution IV"}'

How a call ends
---------------
ok        the tool returned a result
invalid   the input did not fit the tool's inputs, or no tool has that name: the caller's mistake,
          and a sign that the tool's description did not say enough
refused   the tool took the input and returned an error: it cannot do this, and said why
crashed   the tool raised an exception: a fault of the library, recorded with where it was raised

A call that is ok can still hold a part that was refused (one analysis of several asked for, or a
measure that is null with a note on why), and warnings the library raised. The trace's line names
those parts and counts those warnings.

Exit codes
----------
0   the tool returned a result
1   bad usage (unknown tool, unreadable input, malformed JSON)
2   the call was invalid, refused or crashed; it is in the trace all the same
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import process_improve.tool_spec as tools  # the module itself: the package gives its names lazily, under a lock

EXIT_USAGE = 1
EXIT_TOOL_ERROR = 2


def _registry() -> ModuleType:
    """Return the tool registry, with every tool of the package in it."""
    tools.discover_tools()
    return tools


def _where(error: BaseException) -> str | None:
    """Return the last line of the library that the exception passed through, as ``file.py:line``."""
    frames = [f for f in traceback.extract_tb(error.__traceback__) if "process_improve" in Path(f.filename).parts]
    frames = [f for f in frames if f.filename != __file__]  # this module makes the call: the fault is past it
    return f"{Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else None


def refused_parts(output: object) -> list[str]:
    """Name the parts of an output that the tool did not give: each holds an error, or is null with a note on why.

    ``evaluate_design`` gives a full factorial ``resolution: null`` and says in ``notes["resolution"]`` that it
    is no fraction. That is the part refused as surely as one that holds an error.
    """
    if not isinstance(output, dict):
        return []
    notes = output.get("notes")
    noted = notes if isinstance(notes, dict) else {}
    return [
        name
        for name, part in output.items()
        if (isinstance(part, dict) and "error" in part) or (part is None and noted.get(name))
    ]


def run(tool: str, tool_input: dict[str, Any], call_id: str) -> dict[str, Any]:
    """Make one call, time it, and return its line of the trace: how it ended, its input and its output."""
    registry = _registry()
    where = None
    started = datetime.now(UTC).isoformat(timespec="seconds")
    start = time.perf_counter()
    try:
        output = registry.execute_tool_call(tool, tool_input)
        outcome = "refused" if isinstance(output, dict) and "error" in output else "ok"
    except (registry.ToolInputInvalidError, ValueError) as error:  # ValueError: no tool has that name
        known = tool in {spec["name"] for spec in registry.get_tool_specs()}
        if known and not isinstance(error, registry.ToolInputInvalidError):
            output, outcome, where = {"error": f"ValueError: {error}"}, "crashed", _where(error)
        else:
            output, outcome = {"error": str(error)}, "invalid"
    except Exception as error:  # noqa: BLE001 - whatever a tool raises is a fault to record, not to hide
        output = {"error": f"{type(error).__name__}: {error}"}
        outcome, where = "crashed", _where(error)
    seconds = round(time.perf_counter() - start, 3)
    record = {"id": call_id, "tool": tool, "outcome": outcome, "started": started, "seconds": seconds, "where": where}
    record["refused_parts"] = refused_parts(output)
    record["warnings"] = len(output.get("library_warnings", [])) if isinstance(output, dict) else 0
    return record | {"input": tool_input, "output": output}


def call(tool: str, tool_input: dict[str, Any], trace: Path) -> dict[str, Any]:
    """Make one call and append its line to the trace, numbered after the lines the trace holds. Return the line."""
    made = sum(1 for line in trace.read_text(encoding="utf-8").splitlines() if line.strip()) if trace.exists() else 0
    record = run(tool, tool_input, f"T{made + 1}")
    with trace.open("a", encoding="utf-8") as lines:
        lines.write(json.dumps(record, default=str) + "\n")
    return record


def _read_input(source: str) -> dict[str, Any]:
    """Read a tool's input: a JSON file, or JSON itself."""
    try:
        is_file = Path(source).is_file()
    except (OSError, ValueError):  # longer than a file's name may be, or with a character no name holds: JSON itself
        is_file = False
    text = Path(source).read_text(encoding="utf-8") if is_file else source
    try:
        tool_input = json.loads(text)
    except json.JSONDecodeError as error:
        what = "the input is not JSON, and no file has that name" if text is source else f"{source} is not JSON"
        sys.exit(f"{what}: {error}")
    if not isinstance(tool_input, dict):
        sys.exit("the input must be a JSON object")
    return tool_input


def listing() -> dict[str, str]:
    """Return every tool by name, with the first line of its description: what ``list`` prints."""
    specs = sorted(_registry().get_tool_specs(), key=lambda spec: spec["name"])
    return {spec["name"]: spec["description"].strip().splitlines()[0][:110] for spec in specs}


def spec(tool: str) -> str | None:
    """Return one tool's inputs in full, as ``spec`` prints them; None when no tool has that name."""
    found = [each for each in _registry().get_tool_specs() if each["name"] == tool]
    return json.dumps(found[0], indent=1) if found else None


def printed(record: dict[str, Any]) -> str:
    """Return what ``call`` prints of a call: its id, how it ended and its time, then its output."""
    output = json.dumps(record["output"], default=str, indent=1)
    return f"{record['id']} {record['outcome']} {record['seconds']} s\n{output}"


def main(argv: list[str]) -> int:
    """Run one command: list, spec or call."""
    match argv:
        case ["list"]:
            for name, line in listing().items():
                print(f"{name:34s} {line}")
        case ["spec", tool]:
            print(spec(tool) or f"no tool is named {tool!r}: see `list`")
            return 0 if spec(tool) else EXIT_USAGE
        case ["call", trace, tool, source]:
            record = call(tool, _read_input(source), Path(trace))
            print(printed(record))
            return 0 if record["outcome"] == "ok" else EXIT_TOOL_ERROR
        case _:
            print(__doc__)
            return EXIT_USAGE
    return 0
