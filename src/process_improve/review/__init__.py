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

from .calls import call, run
from .render import drawn, page
from .reproduce import script
from .schema import Review, check_review, load_trace, rating

__all__ = ["Review", "call", "check_review", "drawn", "load_trace", "page", "rating", "run", "script"]
