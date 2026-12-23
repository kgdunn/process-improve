# (c) Kevin Dunn, 2010-2026. MIT License.

"""How the text of an expression is read, shared by the parsers of constraints, of formulas and of recipe filters.

:mod:`~process_improve.experiments.designs_constrained` and
:mod:`~process_improve.experiments._rules` read constraints,
:mod:`~process_improve.experiments._formula` model formulas, and
:mod:`~process_improve.workbench._expressions` the filters of a recipe, so what they share lives in a
module that imports none of them.
"""

from __future__ import annotations

import inspect
import re
import sys
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager

#: Longest constraint expression accepted, which also bounds the parse depth.
MAX_EXPRESSION_LENGTH = 500


class UnsafeFormulaError(ValueError):
    """Raised when a model formula contains tokens outside the safe Wilkinson subset.

    Patsy and statsmodels evaluate each formula term as a Python expression, so a
    formula coming from an untrusted source (for example the ``fit_linear_model``
    MCP tool) is a code-execution vector.
    :func:`~process_improve.experiments._formula.validate_formula_is_safe` rejects
    anything that is not a plain Wilkinson formula over known data columns before it
    ever reaches patsy.
    """


class CallTooDeepError(UnsafeFormulaError):
    """Raised when a call leaves too little stack to read a text that is itself within the limits."""


def nfkc(name: str) -> str:
    """Return ``name`` in Unicode NFKC form: how Python's parser spells it in an expression (#808).

    The parser rewrites every identifier into this form, so a factor named with a
    decomposed accent (``e`` and a combining acute) or a full-width letter (``\uff34``) reaches
    a parsed limit as the composed accent or the plain ``T``.
    """
    return unicodedata.normalize("NFKC", name)


#: A quoted text, which keeps its white space (it is a level's label), or a run of white space. An open quote runs to
#: the end of the text, and no part of a match is tried again, so that each character is read once: a pattern that
#: gives an open quote up starts again at the next one, and takes the square of the text's length.
_QUOTED_OR_SPACE = re.compile(r"""('(?:[^'\\]|\\.)*+(?:'|\\?\Z)|"(?:[^"\\]|\\.)*+(?:"|\\?\Z))|\s++""", re.DOTALL)


def one_line(text: str) -> str:
    """Write a formula or a filter on one line: each run of white space outside quotes becomes one space.

    Text pasted from an editor or typed over lines holds line ends, tabs or no-break spaces, which mean no more
    than a space does, and which patsy and Python's parser do not all read. Every function that takes a formula
    or a filter checks and evaluates this text of it. White space is what ``str.isspace`` says; a character that
    only looks like it, as the zero-width space, stays and is refused.
    """
    if not isinstance(text, str):
        raise UnsafeFormulaError(f"A formula or a filter must be a string, got {type(text).__name__}.")
    return _QUOTED_OR_SPACE.sub(lambda match: match.group(1) or " ", text)


#: The most parentheses that may be open at once: Python's tokenizer stops at 200, and a formula is read in a pair.
MOST_PARENTHESES_OPEN = 199

#: The most levels a text may nest: one for each parenthesis, and one for each operator in a row, so one for each
#: term of a sum written out. Python's parser reads more, on every version this package runs on.
MOST_LEVELS = 1000

#: What nests in a text: a quoted text (which does not), an operator of a sum, a bracket, a comma, any other operator.
_NESTS = re.compile(
    r"""(?P<quoted>'(?:[^'\\]|\\.)*+(?:'|\\?\Z)|"(?:[^"\\]|\\.)*+(?:"|\\?\Z))|(?P<sum>[-+])|(?P<open>[(\[{])"""
    r"""|(?P<close>[)\]}])|(?P<comma>,)|(?P<other>\*\*|\b(?:not|and|or|if|lambda)\b|[^\w\s])""",
    re.DOTALL,
)

#: The short form that a refusal of a long formula names.
_SHORT_FORM = "write a sum of all pairs in its short form, as (x1 + ... + x40)**2"


def nesting(text: str) -> tuple[int, int]:
    """Return the most parentheses ``text`` has open at once, and a bound on the levels of its parse tree.

    The text is scanned once, without recursion, so the answer depends on the text alone. Within one pair of
    parentheses the levels are the operators of its sum, and those of the summand that nests most.
    """
    deepest = 0
    # Of each open group: the operators of its sum, those of the summand at hand, the levels inside that summand's
    # own parentheses, and the levels of the deepest summand so far.
    open_groups = [[0, 0, 0, 0]]
    for token in _NESTS.finditer(text):
        group = open_groups[-1]
        kind = token.lastgroup
        if kind == "other":
            group[1] += 1
        elif kind == "open":
            group[1] += 1
            open_groups.append([0, 0, 0, 0])
            deepest = max(deepest, len(open_groups) - 1)
        elif kind == "close" and len(open_groups) > 1:
            inside = _levels(open_groups.pop())
            open_groups[-1][2] = max(open_groups[-1][2], inside)
        elif kind in {"sum", "comma"}:
            group[3] = max(group[3], group[1] + group[2])
            group[0] += 1
            group[1] = group[2] = 0
    while len(open_groups) > 1:  # parentheses that are never closed
        inside = _levels(open_groups.pop())
        open_groups[-1][2] = max(open_groups[-1][2], inside)
    return deepest, _levels(open_groups[0])


def _levels(group: list[int]) -> int:
    return group[0] + max(group[3], group[1] + group[2])


def refuse_deep_text(text: str, error: type[ValueError] = ValueError) -> None:
    """Raise ``error`` if ``text`` nests past :data:`MOST_PARENTHESES_OPEN` or :data:`MOST_LEVELS`.

    The limits are fixed, so a text gets the same answer wherever it is read.
    """
    parentheses, levels = nesting(text)
    if parentheses > MOST_PARENTHESES_OPEN:
        raise error(
            f"The text has {parentheses:,} parentheses open at once, and the limit is {MOST_PARENTHESES_OPEN}: write "
            "it with fewer."
        )
    if levels > MOST_LEVELS:
        raise error(
            f"The text nests {levels:,} levels deep, one for each term of a sum, operator in a row or parenthesis, and "
            f"the limit is {MOST_LEVELS:,}: use fewer, or {_SHORT_FORM}."
        )


def refuse_shallow_stack(needed: int, *, overflowed: bool = False) -> None:
    """Raise :class:`CallTooDeepError` if fewer than ``needed`` frames of Python's recursion limit are free here.

    ``overflowed`` says that the reading has run out of them, whatever ``needed`` was put at.

    The formula is not at fault then, and the message says so: it gives the depth of the call. Where ``needed`` is
    more than the whole limit, it says that instead, and does not advise a shallower call.
    """
    used, frame = 0, inspect.currentframe()
    while frame is not None:
        used, frame = used + 1, frame.f_back
    limit = sys.getrecursionlimit()
    if overflowed:
        needed = max(needed, limit - used + 1)
    if needed > limit:  # no caller is shallow enough, so do not send the reader to look for one
        raise CallTooDeepError(
            f"The text is within the limits, but reading it needs about {needed:,} frames, and Python's recursion "
            f"limit is {limit:,}: no call is shallow enough for it. Use fewer terms in a row, or {_SHORT_FORM}."
        )
    if needed > limit - used:
        raise CallTooDeepError(
            f"This call is too deep to read the text, which is itself within the limits. The call is {used:,} frames "
            f"deep, reading the text needs about {needed:,} more, and Python's recursion limit of {limit:,} leaves "
            f"{max(limit - used, 0):,}. Call from a shallower stack, or {_SHORT_FORM}."
        )


@contextmanager
def refuse_unreadable(text: str, error: type[ValueError] = ValueError, frames_a_level: int = 2) -> Iterator[None]:
    """Raise ``error`` where reading ``text`` runs out of stack: Python's parser and the walks of its tree recurse.

    The cause is the text where it nests past the limits (:func:`refuse_deep_text`), and else the depth of the call
    (:func:`refuse_shallow_stack`), at ``frames_a_level`` frames for each level of the text.
    """
    try:
        yield
    except MemoryError:  # the parser's own stack, which the caller's depth does not touch
        refuse_deep_text(text, error)
        raise error("The text nests too deep for Python's parser: write it with fewer parentheses.") from None
    except RecursionError:
        refuse_deep_text(text, error)
        refuse_shallow_stack(frames_a_level * nesting(text)[1], overflowed=True)
