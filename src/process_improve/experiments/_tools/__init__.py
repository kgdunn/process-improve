# (c) Kevin Dunn, 2010-2026. MIT License.
"""Per-tool MCP wrappers for designed experiments (ENG-02).

Each module in this package defines exactly one agent-callable tool: a pydantic
input model, a ``@tool_spec``-decorated wrapper function, and a ``_register(...)``
call. The shared registration primitives live here (rather than in
``experiments.tools``) so the per-tool modules and the ``experiments.tools``
aggregator can both import them without an import cycle.
"""

from __future__ import annotations

import logging

import numpy as np
from patsy import PatsyError

# Shared registration primitives consumed by the per-tool submodules. Declared
# in __all__ so CodeQL does not flag them as unused globals (they are used from
# sibling modules, not within this package __init__).
__all__ = [
    "MAX_DESIGN_FACTORS",
    "MAX_TOOL_RESPONSES",
    "MAX_TOOL_RUNS",
    "_EXPERIMENTS_TOOL_NAMES",
    "_TOOL_EXPECTED_EXCEPTIONS",
    "_register",
    "logger",
]

# Keep the logger name byte-identical to the pre-split ``experiments.tools``
# module so log output and any name-based filtering are unaffected.
logger = logging.getLogger("process_improve.experiments.tools")

# Per the ENG-11 error-handling style guide, every tool wrapper narrows
# its ``except`` to this canonical set so that anything *outside* this
# set propagates up to ``mcp_server._serialise_tool_error`` and gets
# redacted before reaching the caller (SEC-18 / #267).
_TOOL_EXPECTED_EXCEPTIONS: tuple[type[BaseException], ...] = (
    ValueError,
    TypeError,
    KeyError,
    np.linalg.LinAlgError,
    PatsyError,
)

_EXPERIMENTS_TOOL_NAMES: list[str] = []

#: Most factors a design tool takes. A design is runs x factors, so an unbounded list let one call build a
#: matrix of hundreds of megabytes (#1819). Supersaturated designs and GO-SSDs have more factors than runs; a
#: GO-SSD is built for up to 39,800 factors, but analyze_go_ssd takes at most 1,000 columns and 500 runs, which
#: hold a GO-SSD of up to 912 factors.
MAX_DESIGN_FACTORS = 1000
#: Most runs a design tool builds, as the safe mode's cap on ``budget`` (tool_safety._SCALAR_CAPS).
MAX_TOOL_RUNS = 10_000
#: Most responses a run sheet or a simulated process takes.
MAX_TOOL_RESPONSES = 50


def _register(name: str) -> None:
    _EXPERIMENTS_TOOL_NAMES.append(name)
