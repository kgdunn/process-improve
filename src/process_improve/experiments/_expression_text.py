# (c) Kevin Dunn, 2010-2026. MIT License.

"""How the text of an expression is read, shared by the parsers of constraints, of formulas and of recipe filters.

:mod:`~process_improve.experiments.designs_constrained` and
:mod:`~process_improve.experiments._rules` read constraints,
:mod:`~process_improve.experiments._formula` model formulas, and
:mod:`~process_improve.workbench._expressions` the filters of a recipe, so what they share lives in a
module that imports none of them.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager

#: Longest constraint expression accepted, which also bounds the parse depth.
MAX_EXPRESSION_LENGTH = 500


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
    if not isinstance(text, str):  # the caller's own check refuses it
        return text
    return _QUOTED_OR_SPACE.sub(lambda match: match.group(1) or " ", text)


def too_deep(text: str) -> str:
    """Say that ``text`` is too long or too deeply nested for the parsers, which recurse."""
    return (
        f"The text, of {len(text):,} characters, has too many terms or parentheses in a row to be read; write it "
        "with fewer."
    )


@contextmanager
def refuse_unreadable(text: str, error: type[ValueError] = ValueError) -> Iterator[None]:
    """Raise ``error`` where reading ``text`` runs out of stack: Python's parser and the walks of its tree recurse."""
    try:
        yield
    except (RecursionError, MemoryError):
        raise error(too_deep(text)) from None
