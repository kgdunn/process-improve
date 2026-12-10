"""Review a document about a designed experiment: record the tool calls, check the review, and draw it.

A reviewer (a person, or a language model) reads a document and judges it. The tools of this package
compute. This subpackage is what stands between the two and the reader:

``calls``      makes one tool call and records it: its input, its output, how it ended and its time
``schema``     the one structure a review has, and the checker that refuses a number no call gave
``reproduce``  writes the Python code that makes every call again and compares every number
``link``       packs the runs of the main fit as a study that opens in Factorial (https://factori.al/)
``render``     draws a checked review as one HTML page
``stats``      what a set of reviews says about the tools: calls, endings, times, order

From a shell, ``python -m process_improve.review`` runs each of them: see ``__main__``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .calls import call, listing, run
from .render import drawn, page
from .reproduce import script
from .schema import WORDS, Review, check_review, load_trace, rating

__all__ = [
    "Review",
    "brief",
    "call",
    "check_review",
    "drawn",
    "instructions",
    "load_trace",
    "page",
    "rating",
    "run",
    "script",
]


def instructions() -> str:
    """Return how to make a review, then the structure a review has: what a reviewer reads first."""
    here = Path(__file__).parent  # they ship with the code they describe, so the two cannot differ
    return "\n".join((here / name).read_text(encoding="utf-8") for name in ("instructions.md", "structure.md"))


def brief() -> dict[str, Any]:
    """Return what a reviewer with no shell is given: what the commands ``instructions``, ``list`` and ``schema`` print.

    A service that puts a language model between a reader and these tools sends the model this, as JSON, in
    place of those commands: the instructions, each tool's line, and the structure of a review as JSON Schema.
    The fixed words of a review let the service count one without keeping it.
    """
    return {
        "instructions": instructions(),
        "tools": listing(),
        "structure": Review.model_json_schema(),
        "words": {name: list(of) for name, of in WORDS.items()},
    }
