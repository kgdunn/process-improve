"""Review a document about a designed experiment, from a shell.

::

    python -m process_improve.review instructions                          # how to make a review: read this first
    python -m process_improve.review schema                                # the structure of a review, as JSON Schema
    python -m process_improve.review list                                  # every tool, one line each
    python -m process_improve.review spec TOOL                             # one tool's inputs, in full
    python -m process_improve.review call TRACE TOOL INPUT                 # make a call and record it
    python -m process_improve.review check REVIEW TRACE [DOCUMENT]         # OK and the verdict, or what to fix
    python -m process_improve.review page REVIEW TRACE PAGE [REPOSITORY]   # draw a checked review as a page
    python -m process_improve.review code REVIEW TRACE                     # the Python code that reproduces it
    python -m process_improve.review link REVIEW TRACE [REPOSITORY]        # the link that opens its runs in Factorial
    python -m process_improve.review stats FOLDER [--json]                 # what a set of reviews says of the tools
    python -m process_improve.review rules TABLE REVIEW TRACE [DOCUMENT]   # a review by fixed rules: no language model

``TRACE`` is a file of tool calls, one per line, which ``call`` appends to. ``INPUT`` is a tool's input: a
JSON file, or JSON itself. Each command's module says the rest.
"""

from __future__ import annotations

import json
import sys

from . import calls, instructions, link, render, reproduce, rules, schema, stats

COMMANDS = {
    "check": schema.main,
    "page": render.main,
    "code": reproduce.main,
    "link": link.main,
    "stats": stats.main,
    "rules": rules.main,
}


def main(argv: list[str]) -> int:
    """Run one command, and return its exit code."""
    match argv:
        case ["list" | "spec" | "call", *_]:
            return calls.main(argv)
        case [command, *rest] if command in COMMANDS:
            return COMMANDS[command](rest)
        case ["instructions"]:
            print(instructions())
            return 0
        case ["schema"]:
            print(json.dumps(schema.Review.model_json_schema(), indent=1))
            return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
