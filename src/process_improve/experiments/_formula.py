# (c) Kevin Dunn, 2010-2026. MIT License. Based on own private work over the years.
"""Reading, checking and rewriting a model formula: what the design generators and the fits both need of one.

Nothing here fits a model, so nothing here needs statsmodels: a design is generated, scored and augmented with
this module alone, and the fitting code in :mod:`process_improve.experiments._lm` loads statsmodels when a
model is first fitted (#1235).
"""

from __future__ import annotations

import ast
import contextlib
import itertools
import keyword
import re
import warnings
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any, TypeVar, cast

import numpy as np
import pandas as pd
from patsy import PatsyError, dmatrix
from patsy.categorical import CategoricalSniffer
from patsy.missing import NAAction
from patsy.parse_formula import ParseNode, parse_formula

from process_improve._warnings import user_stacklevel
from process_improve.experiments._expression_text import (
    CallTooDeepError,
    UnsafeFormulaError,
    one_line,
    refuse_deep_text,
    refuse_shallow_stack,
    refuse_unreadable,
)

# Characters permitted in a safe Wilkinson formula: column-name characters,
# whitespace, and the structural operators (~ + - * : ^) plus grouping parens.
# Notably excluded: quotes, '.', ',', '[', ']', '=', '!', '@', '%', backslash -
# i.e. everything needed to build a Python expression, attribute access, string
# literal, or function-call argument list.
_FORMULA_ALLOWED_CHARS = re.compile(r"^[A-Za-z0-9_ \t\r\n~+\-*:^()]*$")
_FORMULA_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_]\w*$")

# Patsy transform helpers that wrap an arithmetic expression without naming a
# data column: ``I(...)`` (identity / "as-is") and ``Q(...)`` (quote a name).
_TRANSFORM_FUNCS = frozenset({"I", "Q"})

# Patsy categorical-contrast helpers. These are pure (they only re-code a
# categorical column into contrast columns), so they are safe to allow inside a
# formula. ``C(col)`` and ``C(col, Sum)`` / ``Treatment`` / ``Poly`` etc. let a
# caller specify explicit contrasts for a categorical factor. Their arguments
# are restricted (see ``_check_categorical_arg``) to data columns, other
# contrast helpers, and literals; never arbitrary calls.
_CATEGORICAL_FUNCS = frozenset({"C", "Treatment", "Sum", "Diff", "Helmert", "Poly"})

# Curated allowlist of numpy callables permitted inside a formula when
# ``allow_numpy=True``. These are pure, element-wise math transforms. We do NOT
# allow arbitrary ``np.<anything>`` because numpy also exposes dangerous I/O such
# as ``np.load`` (which deserializes pickles) and ``np.fromfile``.
_NUMPY_ALLOWED_FUNCS = frozenset(
    {
        "log",
        "log10",
        "log2",
        "log1p",
        "exp",
        "expm1",
        "sqrt",
        "cbrt",
        "square",
        "power",
        "reciprocal",
        "sign",
        "abs",
        "absolute",
        "sin",
        "cos",
        "tan",
        "arcsin",
        "arccos",
        "arctan",
        "sinh",
        "cosh",
        "tanh",
    }
)


def validate_identifier_is_safe(name: object) -> None:
    """Reject a column / response name that is not a plain Python identifier.

    User-supplied names (``design_matrix`` dict keys, ``response_column``) are
    interpolated into a patsy formula, so a name such as ``"A); import os; ("``
    is an injection vector. We require a bare identifier and forbid dunders.

    Parameters
    ----------
    name:
        The candidate column or response name.

    Raises
    ------
    UnsafeFormulaError
        If *name* is not a string, contains ``__``, or is not a plain identifier.
    """
    if not isinstance(name, str):
        raise UnsafeFormulaError(f"name must be a string, got {type(name).__name__}. Try {suggest_identifier(name)!r}.")
    if "__" in name:
        raise UnsafeFormulaError(
            f"name {name!r} may not contain '__' (dunder access is forbidden). Try {suggest_identifier(name)!r}."
        )
    if not _IDENTIFIER_RE.match(name):
        raise UnsafeFormulaError(
            f"name {name!r} is not a plain identifier; only letters, digits and '_' are allowed "
            f"(and it may not start with a digit). Try {suggest_identifier(name)!r}."
        )


def validate_identifiers_are_safe(names: Iterable[object]) -> None:
    """Apply :func:`validate_identifier_is_safe` to each name, and refuse all the unsafe ones in one error.

    The error maps each refused name to a :func:`suggest_identifier` suggestion. A suggestion that another
    name already has gains ``_2``, ``_3``, ..., so the map can go straight into ``DataFrame.rename``.

    Parameters
    ----------
    names : Iterable[object]
        The candidate column or factor names.

    Raises
    ------
    UnsafeFormulaError
        If any name is not a plain identifier.
    """
    names = list(names)
    refused = []
    for name in names:
        try:
            validate_identifier_is_safe(name)
        except UnsafeFormulaError:
            refused.append(name)
    if not refused:
        return
    taken = {str(name) for name in names}
    renames = {}
    for name in refused:
        renames[name] = _unused_name(suggest_identifier(name), taken)
        taken.add(renames[name])
    raise UnsafeFormulaError(
        f"{refused!r} cannot go in a model formula: a name there is letters, digits and '_', does not start "
        f"with a digit and does not hold '__'. Rename them, for example with .rename(columns={renames!r})."
    )


def _unused_name(stem: str, taken: set[str]) -> str:
    """Return *stem*, or the first of ``stem_2``, ``stem_3``, ... that is not in *taken*."""
    new, count = stem, 1
    while new in taken:
        count += 1
        new = f"{stem.rstrip('_')}_{count}"
    return new


#: Symbols that column names often hold, as words, so that a suggested name keeps their meaning.
_SYMBOL_WORDS = {"%": "pct", "°": "deg", "#": "num"}


def suggest_identifier(name: object) -> str:
    """Suggest a name close to *name* that :func:`validate_identifier_is_safe` and Python both accept.

    ``%``, ``°`` and ``#`` become ``pct``, ``deg`` and ``num``. Each run of other characters that a name
    cannot hold becomes one ``_``, and an ``_`` at either end is removed. A name that then does not start
    with a letter gets an ``x`` in front, and a Python keyword gets an ``_`` after it.

    Parameters
    ----------
    name : object
        The refused name. A name that is not a string is read as its ``str``.

    Returns
    -------
    str
        The suggested name.

    Examples
    --------
    >>> [suggest_identifier(name) for name in ["Water %", "Temp (°C)", "2nd stage", "lambda", 0]]
    ['Water_pct', 'Temp_deg_C', 'x2nd_stage', 'lambda_', 'x0']
    """
    text = str(name)
    for symbol, word in _SYMBOL_WORDS.items():
        text = text.replace(symbol, f" {word} ")
    # The guard's \w takes "²", which Python does not, and Python takes "·", which \w does not: keep neither.
    kept = "".join(char if _IDENTIFIER_RE.match(f"x{char}") and f"x{char}".isidentifier() else " " for char in text)
    text = re.sub(r"[ _]+", "_", kept).strip("_")
    if not _IDENTIFIER_RE.match(text):  # empty, or it starts with a digit or a letter outside A-Z
        text = f"x{text}"
    return f"{text}_" if keyword.iskeyword(text) else text


def validate_formula_is_safe(
    formula: str,
    allowed_names: Iterable[str],
    *,
    allow_transforms: bool = False,
    allow_numpy: bool = False,
    stand_ins: Mapping[str, str] | None = None,
) -> None:
    """Reject a model ``formula`` that is not a safe Wilkinson formula over *allowed_names*.

    This is the guard for untrusted callers (e.g. the ``fit_linear_model`` tool).
    Patsy evaluates every formula term as a Python expression with builtins and
    numpy in scope, so a string such as ``y ~ I(__import__('os').system('id'))``
    would execute arbitrary code.

    By default only a plain Wilkinson formula is allowed:

    * identifiers that name an actual data column,
    * the operators ``~ + - * :`` and grouping parentheses,
    * integer literals (for powers like ``(A + B)**2``) and white space, over any number of
      lines (:func:`one_line`).

    Any quote, dot, comma, dunder, or unknown identifier (``np``, ``I``,
    ``__import__``, ...) is rejected.

    A term crossed with itself (``A**2``, ``A:A``, ``A*A``) is refused in every mode: in a model formula it is
    ``A``, not its square, so a caller who writes the square as Python does would get a model without it and no
    notice. So is ``^``, which patsy does not read as a power: it works out the bitwise ``A ^ 2`` of integers.
    A power of a group, ``(A + B)**2``, keeps its usual meaning: each factor and their interaction, no square.

    The optional flags relax this for trusted-but-still-validated callers. They
    switch on an AST-based check that admits a curated set of transforms while
    still rejecting attribute access, string literals, dunders, and any call
    other than the allowlisted ones:

    * ``allow_transforms`` - permit ``I(...)`` / ``Q(...)`` wrapping arithmetic
      over data columns (e.g. the ``quadratic`` shorthand's ``I(A ** 2)``).
    * ``allow_numpy`` - additionally permit a curated allowlist of element-wise
      numpy calls such as ``np.log(A)`` or ``np.power(A, 2)``.

    Parameters
    ----------
    formula:
        The model formula in Wilkinson notation, e.g. ``"y ~ A*B"``.
    allowed_names:
        The legal identifier names, i.e. the columns present in the data.
    allow_transforms:
        If true, permit ``I(...)`` / ``Q(...)`` transforms of column arithmetic.
    allow_numpy:
        If true, permit a curated allowlist of element-wise ``np.<func>`` calls.
    stand_ins:
        The columns that *formula* holds under a stand-in (:func:`stand_ins_for`), so that a refusal
        gives their real names.

    Raises
    ------
    UnsafeFormulaError
        If *formula* is not a string, contains a ``__`` dunder, or references a
        token / construct outside the permitted subset; if it crosses a term with
        itself or uses ``^``; or if a column has the name of a function the formula
        calls, such as ``I`` in ``I(P ** 2)``.
    """
    if stand_ins:
        try:
            validate_formula_is_safe(formula, allowed_names, allow_transforms=allow_transforms, allow_numpy=allow_numpy)
        except UnsafeFormulaError as error:
            raise UnsafeFormulaError(real_names(str(error), stand_ins)) from None
        return
    formula = one_line(formula)
    if "__" in formula:
        raise UnsafeFormulaError("formula may not contain '__' (dunder access is forbidden).")

    allowed = {str(name) for name in allowed_names}

    if not allow_transforms and not allow_numpy:
        # Strict plain-Wilkinson path (unchanged behavior).
        if not _FORMULA_ALLOWED_CHARS.match(formula):
            forbidden = sorted({c for c in formula if not _FORMULA_ALLOWED_CHARS.match(c)})
            raise UnsafeFormulaError(f"formula contains forbidden characters: {forbidden}.")
        unknown = sorted({tok for tok in _FORMULA_IDENTIFIER.findall(formula) if tok not in allowed})
        if unknown:
            raise UnsafeFormulaError(
                f"formula references unknown name(s) {unknown}; only data columns are allowed: {sorted(allowed)}."
            )
        if "^" in formula:
            _refuse_caret(formula, allowed)
        refuse_self_crossing(formula, allow_transforms=False)
        return

    if "^" in formula and _holds_caret(formula):
        _refuse_caret(formula, allowed, allow_transforms=allow_transforms, allow_numpy=allow_numpy)
    _validate_formula_ast(formula, allowed, allow_numpy=allow_numpy)
    refuse_self_crossing(formula)


def refuse_self_crossing(formula: str, *, allow_transforms: bool = True) -> None:
    """Raise ``UnsafeFormulaError`` where a formula crosses a term with itself, as ``A**2``, ``A:A`` or ``A*A`` do.

    Patsy reads each as ``A`` (a term is a set of factors), so the square its writer meant would be left out of
    the model without notice. Crossing two groups, as ``(A + B)**2`` or ``(A + B) * (A + C)`` do, is how a
    formula asks for interactions, and passes. A formula that is no expression, as ``A + 0B``, is refused, and
    one that only patsy cannot parse passes: patsy says why.

    Parameters
    ----------
    formula : str
        The model formula, one side of it, or one term. It is parsed, and nothing in it is evaluated.
    allow_transforms : bool, default=True
        Whether the formula may hold ``I(...)``, which decides what the message says to write.
    """
    try:
        tree = _parsed_formula(one_line(formula))
    except PatsyError:
        return
    refuse_deep_text(formula, UnsafeFormulaError)
    _refuse_deep_call(tree)
    for node, operands, _ in _term_bounds(tree):
        if node.type not in {"**", ":", "*", "/"}:
            continue
        (terms, names), (other_terms, other_names) = operands
        exponent = "2"
        if node.type == "**":
            base, exponent = (part.origin.relevant_code() for part in node.args)
            power = _exponent(node.args[1]) or 0
            if power < 1:
                raise UnsafeFormulaError(
                    f"{node.origin.relevant_code()!r}: only a whole number can be the power of a crossing. "
                    f"{_power_advice(base, exponent, allow_transforms)}."
                )
            repeats = power > 1 and (terms == 1 or len(names) == 1)
        else:
            base = min(names & other_names, default="")
            repeats = 1 in (terms, other_terms) and base != ""
        if repeats:
            raise UnsafeFormulaError(
                f"{node.origin.relevant_code()!r} crosses a term with itself, which in a model formula gives the "
                f"term and not a power of it. {_power_advice(base, exponent, allow_transforms)}."
            )


def _power_advice(base: str, exponent: str, allow_transforms: bool) -> str:
    """Say what to write for a power of *base* that a formula cannot hold as it was written."""
    if re.search(rf"\b({'|'.join(sorted(_CATEGORICAL_FUNCS))})\s*\(", base):
        return f"A category has no power: name {base} once"
    if not allow_transforms:
        return f"This formula takes no I(...): put the power in a column of the data and name it, or name {base} once"
    return f"Write I({base.replace(':', '*')} ** {exponent}) for the power of a number, or name {base} once"


def _holds_caret(formula: str) -> bool:
    """Say whether ``^`` is an operator in *formula*, and not a character of a level's label."""
    trees = filter(None, map(_parsed_side, formula.split("~")))
    return any(isinstance(node, ast.BitXor) for tree in trees for node in ast.walk(tree))


def _refuse_caret(
    formula: str, allowed: set[str], *, allow_transforms: bool = False, allow_numpy: bool = False
) -> None:
    """Refuse a formula that holds ``^``, saying what to write: what a reader of ``^`` as a power would mean."""
    refuse_deep_text(formula, UnsafeFormulaError)
    try:
        validate_formula_is_safe(
            formula.replace("^", "**"), allowed, allow_transforms=allow_transforms, allow_numpy=allow_numpy
        )
    except UnsafeFormulaError as error:
        instead = f"Written with '**' instead: {error}"
    else:
        instead = "Write '**' in its place."
    raise UnsafeFormulaError(f"'^' is not a power in a model formula, but Python's bitwise operator. {instead}")


def _validate_formula_ast(formula: str, allowed: set[str], *, allow_numpy: bool) -> None:
    """AST-based validation of a formula that may contain ``I()``/``np`` transforms.

    Each side of the ``~`` is parsed as a Python expression and walked against a
    strict node allowlist. The interaction operator ``:`` is rewritten to ``*``
    so the side parses (the two are structurally equivalent for our purposes).
    """
    sides = formula.split("~")
    if len(sides) > 2:
        raise UnsafeFormulaError("formula may contain at most one '~'.")

    for side in sides:
        # ``:`` (interaction) is a patsy structural operator; map it to ``*`` so the
        # side is parseable Python.
        expr = side.replace(":", "*").strip()
        if not expr:
            continue
        tree = _python_tree(expr, formula)
        if tree is None:
            raise UnsafeFormulaError(f"formula side {side.strip()!r} is not a valid expression.")
        with refuse_unreadable(formula, UnsafeFormulaError):
            _check_formula_node(tree.body, allowed, allow_numpy=allow_numpy)
        _check_no_column_hides_a_call(tree, allowed)


def _called_names(tree: ast.AST) -> list[ast.Name]:
    """Return the names a parsed formula side calls: ``I`` in ``I(A ** 2)``, ``np``, and ``Sum`` in ``C(A, Sum)``."""
    called = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func.value if isinstance(node.func, ast.Attribute) else node.func  # np.log(A) calls np
        if isinstance(func, ast.Name):
            called.append(func)
        if isinstance(node.func, ast.Name) and node.func.id == "C":  # the contrast in C(A, Sum) is called too
            called += [arg for arg in node.args[1:] if isinstance(arg, ast.Name)]
    return called


def _check_no_column_hides_a_call(tree: ast.AST, columns: set[str]) -> None:
    """Refuse a column that has the name of a function the formula calls.

    Patsy looks a name up in the data before its own functions, so a column named ``I``
    turns every ``I(P ** 2)`` into a call of the column, and a column named ``C`` does the
    same to ``C(A, Sum)``. Each fails with "'Series' object is not callable". The library's
    own entry points fit such a column under a stand-in name (:func:`stand_ins_for`).
    """
    hidden = sorted({node.id for node in _called_names(tree)} & columns)
    if hidden:
        renames = {name: _unused_name(f"{name}_", columns) for name in hidden}
        raise UnsafeFormulaError(
            f"The formula calls {', '.join(f'{name}()' for name in hidden)}, and a column has the same name, "
            f"which patsy finds first and tries to call. Rename the column, for example with "
            f".rename(columns={renames!r})."
        )


def _python_tree(source: str, formula: str) -> ast.Expression | None:
    """Parse *source*, a part of *formula*, as Python; None when it is no expression, a refusal when it is too deep.

    Every part of a formula that Python's parser reads is read here.
    """
    with refuse_unreadable(formula, UnsafeFormulaError):
        try:
            return ast.parse(source.encode(errors="surrogatepass"), mode="eval")
        except (SyntaxError, ValueError, OverflowError):
            refuse_deep_text(formula, UnsafeFormulaError)  # Python's parser calls 200 parentheses a syntax error
            return None


def _parsed_side(side: str) -> ast.Expression | None:
    """Parse one side of a formula as Python, or return None when it does not parse.

    ``:`` becomes ``*`` as in :func:`_validate_formula_ast`, and the side is parsed in parentheses, so it may
    start with a space or run over lines. Every name keeps its place in ``side``, one byte on in its first line.
    """
    return _python_tree(f"({side.replace(':', '*')})", side)


def numpy_arguments(formula: str) -> set[str]:
    """Return the names a formula passes to a numpy function: ``x`` of ``np.reciprocal(x)`` or ``np.log(x + 1)``.

    A name the formula calls, such as ``np`` of ``np.log(np.abs(x))``, is left out.
    """
    named: set[str] = set()
    for tree in filter(None, map(_parsed_side, formula.split("~"))):
        called = {id(name) for name in _called_names(tree)}
        for call in ast.walk(tree):
            func = getattr(call, "func", None)
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "np":
                named |= {n.id for n in ast.walk(call) if isinstance(n, ast.Name) and id(n) not in called}
    return named


def floats_for_numpy(data: _Frame, formula: str) -> _Frame:
    """Return ``data`` with each integer column that ``formula`` passes to a numpy function as floats.

    numpy keeps an integer's type, so ``np.reciprocal(2)`` is 0, where the formula means 0.5.
    """
    names = numpy_arguments(formula)
    integers = {c for c, dtype in data.dtypes.items() if c in names and dtype.kind in ("i", "u")}
    return data.astype(dict.fromkeys(integers, float)) if integers else data


def stand_ins_for(formula: str, columns: Iterable[str]) -> dict[str, str]:
    """Map each column whose name *formula* calls to a name no column has: ``I`` to ``I_``, or ``I_2`` if that is taken.

    Patsy finds a column before its own function of the same name (see :func:`_check_no_column_hides_a_call`).
    The model is fitted with the column under its stand-in (:func:`with_stand_ins`), and the results are
    reported under its real name (:func:`real_names`), so a factor can be named ``I`` in a model with squares,
    or ``C`` in one with contrasts. A column the formula only names, as ``I`` in ``y ~ I + P``, keeps its name.

    Parameters
    ----------
    formula : str
        The model formula, or one side of it. One that does not parse maps nothing, and
        :func:`validate_formula_is_safe` then refuses it.
    columns : Iterable[str]
        The names of the data columns.

    Returns
    -------
    dict[str, str]
        Each hidden column's name, mapped to its stand-in; empty when the formula hides none.
    """
    if not isinstance(formula, str):
        return {}
    taken = {str(name) for name in columns}
    called = {node.id for side in formula.split("~") if (tree := _parsed_side(side)) for node in _called_names(tree)}
    stand_ins = {}
    for name in sorted(called & taken):
        stand_ins[name] = _unused_name(f"{name}_", taken)
        taken.add(stand_ins[name])
    return stand_ins


def with_stand_ins(formula: str, stand_ins: Mapping[str, str]) -> str:
    """Write *formula* with each column in *stand_ins* under its stand-in; the functions it calls keep their names.

    ``y ~ I + I(I ** 2)`` with ``{"I": "I_"}`` becomes ``y ~ I_ + I(I_ ** 2)``.
    """
    if not stand_ins:
        return formula
    return "~".join(_side_with_stand_ins(side, stand_ins) for side in formula.split("~"))


def _side_with_stand_ins(side: str, stand_ins: Mapping[str, str]) -> str:
    """Write one side of a formula with each column in *stand_ins* under its stand-in (see :func:`with_stand_ins`)."""
    tree = _parsed_side(side)
    if tree is None:
        return side
    called = {id(node) for node in _called_names(tree)}
    text = side.encode()  # the parser counts columns in bytes
    starts = list(itertools.accumulate((len(line) + 1 for line in text.split(b"\n")), initial=0))
    columns = [node for node in ast.walk(tree) if isinstance(node, ast.Name) and id(node) not in called]
    for node in sorted(columns, key=lambda node: (node.lineno, node.col_offset), reverse=True):
        if node.id in stand_ins and node.end_lineno is not None and node.end_col_offset is not None:
            start = starts[node.lineno - 1] + node.col_offset - (node.lineno == 1)  # less the "(" around the side
            end = starts[node.end_lineno - 1] + node.end_col_offset - (node.end_lineno == 1)
            text = text[:start] + stand_ins[node.id].encode() + text[end:]
    return text.decode()


_Value = TypeVar("_Value")
_Frame = TypeVar("_Frame", bound=pd.DataFrame)


def real_names(value: _Value, stand_ins: Mapping[str, str]) -> _Value:
    """Return *value* with each stand-in of *stand_ins* read as the name it stands for.

    A stand-in is replaced where it stands as a name of its own, so ``I(I_ ** 2)`` reads
    ``I(I ** 2)`` and ``I_:P`` reads ``I:P``. A column really named ``I_`` keeps its name, since a
    stand-in is a name that no column has (:func:`stand_ins_for`), and so does a level label
    after patsy's ``[T.``.

    Parameters
    ----------
    value : str, dict, list or tuple
        The results: strings, and dicts, lists and tuples of them, nested to any depth. Keys are
        read as well as values; anything else is returned as it is.
    stand_ins : Mapping[str, str]
        Each real name, mapped to its stand-in.

    Returns
    -------
    str, dict, list or tuple
        The same structure, under the real names.
    """
    if not stand_ins:
        return value
    real = {stand_in: name for name, stand_in in stand_ins.items()}
    pattern = re.compile(rf"(?<![\w.])({'|'.join(map(re.escape, real))})(?!\w)")

    def read(item: object) -> object:
        if isinstance(item, str):
            return pattern.sub(lambda match: real[match.group(1)], item)
        if isinstance(item, dict):
            return {read(key): read(entry) for key, entry in item.items()}
        if type(item) is list:
            return [read(entry) for entry in item]
        if type(item) is tuple:
            return tuple(read(entry) for entry in item)
        return item

    return cast("_Value", read(value))


def _check_formula_node(node: ast.AST, allowed: set[str], *, allow_numpy: bool) -> None:
    """Recursively validate a single AST node from a formula expression."""
    if isinstance(node, ast.BinOp):
        _check_binary_operator(node)
        _check_formula_node(node.left, allowed, allow_numpy=allow_numpy)
        _check_formula_node(node.right, allowed, allow_numpy=allow_numpy)
        return

    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.UAdd, ast.USub)):
            raise UnsafeFormulaError(f"unary operator {type(node.op).__name__} is not allowed in a formula.")
        _check_formula_node(node.operand, allowed, allow_numpy=allow_numpy)
        return

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise UnsafeFormulaError(f"literal {node.value!r} is not allowed in a formula.")
        return

    if isinstance(node, ast.Name):
        if node.id not in allowed:
            raise UnsafeFormulaError(
                f"formula references unknown name(s) [{node.id!r}]; only data columns are allowed: {sorted(allowed)}."
            )
        return

    if isinstance(node, ast.Call):
        _check_formula_call(node, allowed, allow_numpy=allow_numpy)
        return

    raise UnsafeFormulaError(f"construct {type(node).__name__} is not allowed in a formula.")


def _check_binary_operator(node: ast.BinOp) -> None:
    """Refuse an operator outside ``+ - * / **``, and a power whose base is a number."""
    if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
        raise UnsafeFormulaError(f"operator {type(node.op).__name__} is not allowed in a formula.")
    # A power of numbers is worked out in Python's integers, without bound: I(A + 9 ** 9 ** 9) never ends.
    if isinstance(node.op, ast.Pow) and not any(isinstance(name, ast.Name) for name in ast.walk(node.left)):
        raise UnsafeFormulaError("a power in a formula must raise a column, not a number.")


def _check_formula_call(node: ast.Call, allowed: set[str], *, allow_numpy: bool) -> None:
    """Validate a call node: ``I()``/``Q()``, a categorical contrast, or ``np.<func>``."""
    func = node.func

    # Categorical-contrast helpers (C, Treatment, Sum, ...) have their own arg
    # rules (bare contrast names, literals, keyword reference levels).
    if isinstance(func, ast.Name) and func.id in _CATEGORICAL_FUNCS:
        _check_categorical_call(node, allowed, allow_numpy=allow_numpy)
        return

    if node.keywords:
        raise UnsafeFormulaError("keyword arguments are not allowed in a formula call.")

    if isinstance(func, ast.Name) and func.id in _TRANSFORM_FUNCS:
        pass
    elif allow_numpy and isinstance(func, ast.Attribute):
        base = func.value
        if not (isinstance(base, ast.Name) and base.id == "np"):
            raise UnsafeFormulaError("only 'np.<func>' attribute calls are allowed in a formula.")
        if func.attr not in _NUMPY_ALLOWED_FUNCS:
            raise UnsafeFormulaError(
                f"numpy function 'np.{func.attr}' is not in the allowed set {sorted(_NUMPY_ALLOWED_FUNCS)}."
            )
        # A second argument of a ufunc is where it writes its result, as np.sqrt(x, x) writes over x.
        if len(node.args) != (2 if func.attr == "power" else 1):
            raise UnsafeFormulaError(
                f"np.{func.attr} takes {'two arguments' if func.attr == 'power' else 'one argument'} in a formula."
            )
    else:
        raise UnsafeFormulaError(
            "only I()/Q(), categorical contrasts C()/Treatment()/Sum()/Diff()/Helmert()/Poly() "
            "(and, when enabled, np.<func>()) calls are allowed in a formula."
        )

    for arg in node.args:
        if isinstance(arg, ast.Starred):
            raise UnsafeFormulaError("starred arguments are not allowed in a formula call.")
        _check_formula_node(arg, allowed, allow_numpy=allow_numpy)


def _check_categorical_call(node: ast.Call, allowed: set[str], *, allow_numpy: bool) -> None:
    """Validate a categorical-contrast call: ``C()``/``Treatment()``/``Sum()``/..."""
    for arg in node.args:
        if isinstance(arg, ast.Starred):
            raise UnsafeFormulaError("starred arguments are not allowed in a formula call.")
        _check_categorical_arg(arg, allowed, allow_numpy=allow_numpy)
    for kw in node.keywords:
        if kw.arg is None:
            raise UnsafeFormulaError("**kwargs are not allowed in a formula call.")
        _check_literal_or_container(kw.value)


def _check_categorical_arg(node: ast.AST, allowed: set[str], *, allow_numpy: bool) -> None:
    """Validate one argument of a categorical-contrast call (``C``/``Treatment``/...).

    Permitted: a data-column name, a bare contrast helper name (``Sum``), a
    nested contrast call (``Treatment(reference="A")``), or a literal / list of
    literals (reference levels, polynomial degree).
    """
    # A bare contrast-helper name used as the contrast argument, e.g. C(f, Sum).
    if isinstance(node, ast.Name) and node.id in _CATEGORICAL_FUNCS:
        return
    # A nested contrast call, e.g. C(f, Treatment(reference="A")).
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _CATEGORICAL_FUNCS:
        _check_formula_call(node, allowed, allow_numpy=allow_numpy)
        return
    # A literal reference level / degree, or a list/tuple of them.
    if isinstance(node, (ast.Constant, ast.List, ast.Tuple)):
        _check_literal_or_container(node)
        return
    # Otherwise it must be an ordinary allowed node (a data column, I()/Q(), ...).
    _check_formula_node(node, allowed, allow_numpy=allow_numpy)


def _check_literal_or_container(node: ast.AST) -> None:
    """Allow only string / numeric literals, or lists / tuples of them."""
    if isinstance(node, (ast.List, ast.Tuple)):
        for element in node.elts:
            _check_literal_or_container(element)
        return
    if isinstance(node, ast.Constant):
        value = node.value
        if not isinstance(value, bool) and isinstance(value, (str, int, float)):
            return
    raise UnsafeFormulaError("categorical-contrast arguments must be column names, contrast helpers, or literals.")


#: The contrasts that name a level of their factor, and the keyword that names it.
_LEVEL_ARGUMENTS = {"Treatment": "reference", "Sum": "omit"}


def validate_contrast_levels(formula: str, data: pd.DataFrame) -> None:
    """Refuse a contrast that names a level its column does not have, where patsy would, but naming the levels.

    ``C(Block, Treatment('1'))`` asks for the level ``'1'``, a string, and a ``Block`` column of integers
    has the level ``1``: patsy fails with "specified level '1' not found". This raises the same failure
    for the reference level of ``Treatment`` and the omitted level of ``Sum``, with the column's levels and
    a spelling that works. Patsy reads an integer that is not a level as the position of one
    (``Treatment(0)`` is the first level), so an integer is refused only past the last position, and
    where a level is spelled as the integer but the position picks another: of the labels ``'1'``,
    ``'2'`` and ``'3'``, ``Treatment(1)`` is ``'2'``.

    Parameters
    ----------
    formula : str
        The model formula, or its right-hand side, as :func:`validate_formula_is_safe` passed it.
    data : DataFrame
        The data the formula is fitted on.

    Raises
    ------
    ValueError
        If a contrast names a level that its column does not have.
    """
    for side in formula.split("~"):
        tree = _parsed_side(side)
        for node in ast.walk(tree) if tree else ():
            named = _named_level(node)
            if named is None or named[0] not in data.columns:
                continue
            column, contrast, level = named
            sniffer = CategoricalSniffer(NAAction())  # the levels as patsy finds them
            sniffer.sniff(data[column])
            levels = list(sniffer.levels_contrast()[0])
            spelling = next((value for value in levels if str(value) == str(level)), None)
            at = levels[level] if isinstance(level, int) and -len(levels) <= level < len(levels) else None
            if not levels or level in levels or (at is not None and spelling in (None, at)):
                continue
            reading = "" if at is None else f"; patsy would read {level!r} as a position, the level {at!r}"
            raise ValueError(
                f"{ast.unparse(node)} asks for the level {level!r}, which column {column!r} does not have: its "
                f"levels are {levels!r}{reading}. Write the level as the column holds it, as in "
                f"C({column}, {contrast}({levels[0] if spelling is None else spelling!r}))."
            )


def model_terms_at_runs(
    formula: str,
    data: pd.DataFrame,
    eval_env: Any = 0,  # noqa: ANN401
    stand_ins: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Return the columns of a formula's terms at every run, NaN where a term has no value.

    Patsy leaves such a run out of the fit without a word, as ``np.log(x)`` at an ``x`` below 0. This warns, naming
    the term and the runs, and refuses a model that leaves no run.

    Parameters
    ----------
    formula : str
        The model formula, as :func:`validate_formula_is_safe` passed it. The terms of its left side, where it
        has one, are returned beside those of its right side.
    data : DataFrame
        The runs, with no missing value in a column the formula names.
    eval_env : EvalEnvironment or int, default=0
        Where patsy looks up the names the data does not have.
    stand_ins : Mapping[str, str] or None
        The columns that the formula holds under a stand-in, so that the message gives their real names.

    Raises
    ------
    ValueError
        If no run has a value for every term.
    """
    keep_nan = NAAction(NA_types=[])
    with np.errstate(all="ignore"):  # the message below says where, in place of numpy's warning
        columns = pd.concat(
            [
                dmatrix(side, data, eval_env=eval_env, NA_action=keep_nan, return_type="dataframe")
                for side in formula.split("~")
            ],
            axis=1,
        )
    undefined = np.isnan(columns.to_numpy(dtype=float))
    left_out = undefined.any(axis=1)
    if not left_out.any():
        return columns
    named = real_names(list(columns.columns[undefined.any(axis=0)]), stand_ins or {})
    terms = " or ".join(named)
    if left_out.all():
        raise ValueError(
            f"No run has a value for every term of the model: {terms} is not defined at the settings of the runs, as "
            "np.log(x) is not where x is below 0. Shift or scale the factor inside the term, or leave the term out."
        )
    runs = columns.index[left_out].tolist()
    warnings.warn(
        f"{len(runs)} run(s), labelled {runs[:5]}{' and more' if len(runs) > 5 else ''}, were left out of the fit: "
        f"{terms} has no value there, as np.log(x) has none where x is below 0.",
        category=UserWarning,
        stacklevel=user_stacklevel(),
    )
    return columns


def drop_incomplete_runs(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Drop runs with a missing value in a column the analysis uses, warning how many went; refuse when none is left."""
    complete = df[columns].notna().all(axis=1)
    if not complete.any():
        raise ValueError(
            f"No run has a value in every one of {', '.join(map(str, columns))}, so there is nothing to analyze: "
            "each run is missing its response or a factor setting."
        )
    n_dropped = int((~complete).sum())
    if n_dropped:
        warnings.warn(
            f"{n_dropped} run(s) with a missing response, factor setting or weight were left out of the analysis.",
            category=UserWarning,
            stacklevel=user_stacklevel(),
        )
        return df.loc[complete].copy()
    return df


def warn_of_runs_left_out(formula: str, data: pd.DataFrame, stand_ins: Mapping[str, str] | None = None) -> None:
    """Warn of the runs a least-squares fit of ``formula`` to ``data`` leaves out, and refuse a fit that has none.

    A run is left out for a missing value in a column the formula names, or for a term, on either side, that has
    no value there (:func:`model_terms_at_runs`). Neither patsy nor statsmodels says so.
    """
    trees = filter(None, map(_parsed_side, formula.split("~")))
    named = {n.id for tree in trees for n in ast.walk(tree) if isinstance(n, ast.Name)}
    complete = drop_incomplete_runs(data, [column for column in data.columns if column in named])
    model_terms_at_runs(formula, complete, stand_ins=stand_ins)


def named_levels(formula: str, column: str) -> list[tuple[str, object]]:
    """Return the contrast and the level of each ``C(column, Treatment(level))`` or ``Sum(level)`` in *formula*."""
    found = []
    for side in formula.split("~"):
        tree = _parsed_side(side)
        for node in ast.walk(tree) if tree else ():
            named = _named_level(node)
            if named is not None and named[0] == column:
                found.append(named[1:])
    return found


def block_levels(blocks: pd.Series) -> list[Any]:
    """Return the blocks in the order they are coded: numbers by value, so block 10 follows block 9, labels as text."""
    return list(pd.Categorical(blocks.to_numpy()).categories)


def _named_level(node: ast.AST) -> tuple[str, str, object] | None:
    """Return the column, contrast and level of ``C(column, Treatment(level))`` or ``Sum(level)``; else None."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "C"):
        return None
    column, contrast = _argument(node, 0, "data"), _argument(node, 1, "contrast")
    if (
        not isinstance(column, ast.Name)
        or not isinstance(contrast, ast.Call)
        or not isinstance(contrast.func, ast.Name)
        or contrast.func.id not in _LEVEL_ARGUMENTS
        or _argument(node, 2, "levels") is not None  # patsy reads the level among the levels given, not the data's
    ):
        return None
    level = _argument(contrast, 0, _LEVEL_ARGUMENTS[contrast.func.id])
    try:
        return (column.id, contrast.func.id, ast.literal_eval(level)) if level is not None else None
    except ValueError:  # not a literal: validate_formula_is_safe refuses it
        return None


def _argument(call: ast.Call, position: int, keyword: str) -> ast.expr | None:
    """Return the argument of *call* at *position*, or the one passed as *keyword*; None when there is neither."""
    if len(call.args) > position:
        return call.args[position]
    return next((kw.value for kw in call.keywords if kw.arg == keyword), None)


def pairwise_rhs(factors: Sequence[str]) -> str:
    """Write the main effects and two-factor interactions of *factors*: ``(A + B) ** 2``, and ``A`` for one factor."""
    return factors[0] if len(factors) == 1 else f"({' + '.join(factors)}) ** 2"


def forg(x: float, prec: int = 3) -> str:
    """Yanked from the code for Statsmodels / iolib / summary.py and adjusted.

    Formats ``x`` with ``prec`` significant/decimal digits, switching to the
    ``g`` format for very large or very small magnitudes. Any positive ``prec``
    is supported; ``prec=3`` and ``prec=4`` reproduce the original widths.
    """
    width = prec + 6
    if (abs(x) >= 1e4) or (abs(x) < 1e-4):
        return f"{x:{width}.{prec}g}"
    return f"{x:{width}.{prec}f}"


#: Past this many terms in the bound of :func:`check_term_count`, patsy is not asked to list them: 2**14
#: terms took it 0.15 s, and 2**20 (twenty crossed factors) 13 s (#1682).
_MOST_TERMS_LISTED = 2**14


def _parsed_formula(formula: str) -> ParseNode:
    """Return patsy's parse tree of a formula whose sides are expressions, and refuse any other formula.

    Patsy's tokenizer fails a bare ``assert`` on some text that is no expression, as ``A + 0B`` or ``A + 1_``, so
    Python's parser reads each side first.
    """
    sides = formula.split("~")
    if len(sides) > 2:
        raise UnsafeFormulaError("formula may contain at most one '~'.")
    for side in sides:
        if side.strip() and _parsed_side(side) is None:
            raise UnsafeFormulaError(f"formula side {side.strip()!r} is not a valid expression.")
    return parse_formula(formula)


#: The frames patsy's evaluator puts on the stack for each level of a formula: ``eval`` and the operator's function.
_FRAMES_A_LEVEL = 2
#: Frames kept free between here, where a formula is checked, and the deepest call that hands it to patsy.
_FRAMES_TO_SPARE = 40


def _refuse_deep_call(root: ParseNode) -> None:
    """Raise ``CallTooDeepError`` if the call leaves patsy's evaluator, which recurses, too little stack.

    A sum of n terms needs ``2 n + 40`` frames of Python's recursion limit, 1,000 by default. The default
    ``settings.max_formula_terms`` of 100 written out therefore fits from a caller down to about 740 frames deep, and
    380 terms, which that setting must be raised for, from one down to about 180. Written in its short form, as
    ``(x1 + ... + x40)**2``, a model needs the frames of the terms that are written.
    """
    levels, nodes = 0, [root]
    while nodes:
        levels, nodes = levels + 1, [arg for node in nodes for arg in node.args]
    refuse_shallow_stack(_FRAMES_A_LEVEL * levels + _FRAMES_TO_SPARE)


def check_term_count(formula: str) -> None:
    """Raise ``ValueError`` if the right side of ``formula`` expands to more than ``settings.max_formula_terms`` terms.

    The cap of SEC-19 (#268). The terms are first bounded from the parse tree, without listing them:
    a bound within the cap passes, one past :data:`_MOST_TERMS_LISTED` is refused, and between the
    two the terms are listed and counted. The intercept counts as a term, as patsy lists it. None of this
    recurses, so a formula past the cap is told of the cap however deep the call is; one within it is then
    refused if the call leaves patsy too little stack. A formula that patsy cannot parse passes: patsy says why.
    """
    formula = one_line(formula)
    try:
        tree = _parsed_formula(formula)
    except PatsyError:
        return
    except CallTooDeepError:
        # Python 3.11's parser recurses on the caller's stack. Patsy's does not recurse, so the cap is still told;
        # it asserts on some text that is no expression, which Python's parser could not look at here.
        with contextlib.suppress(PatsyError, AssertionError):
            _refuse_terms_past_cap(parse_formula(formula), formula)
        raise
    _refuse_terms_past_cap(tree, formula)
    refuse_deep_text(formula, UnsafeFormulaError)
    _refuse_deep_call(tree)


def _refuse_terms_past_cap(tree: ParseNode, formula: str) -> None:
    """Raise ``ValueError`` if a formula expands to more than ``settings.max_formula_terms`` terms; no recursion."""
    from process_improve.config import settings  # noqa: PLC0415

    cap = settings.max_formula_terms
    right_side = tree.args[-1] if tree.type == "~" else tree
    bound = _term_bound(right_side)[0] + 1
    if bound > max(cap, _MOST_TERMS_LISTED):
        raise ValueError(
            f"formula {formula!r} expands to more than {_MOST_TERMS_LISTED} terms; the SEC-19 cap is "
            f"settings.max_formula_terms={cap}."
        )
    n_terms = bound if bound <= cap else _count_terms(right_side)
    if n_terms > cap:
        raise ValueError(
            f"formula {formula!r} expanded to {n_terms} terms; the SEC-19 cap is settings.max_formula_terms={cap}."
        )


#: What a part of a formula expands to: its terms, each a set of variables, and whether it adds the intercept (True),
#: takes it out (False) or leaves it (None).
_Expanded = tuple[frozenset[frozenset[str]], bool | None]


def _count_terms(right_side: ParseNode) -> int:
    """Return how many terms patsy lists for the right side of a formula, the intercept included, without recursion."""
    found: dict[int, _Expanded] = {}
    for node, _, _ in _term_bounds(right_side):
        found[id(node)] = _expanded(node, [found.pop(id(arg)) for arg in node.args])
    terms, intercept = found[id(right_side)]
    return len(terms) + (intercept is not False)  # patsy puts the intercept in where nothing takes it out


def _expanded(node: ParseNode, operands: list[_Expanded]) -> _Expanded:
    """Return what one node expands to, from its operands, as patsy's evaluator does."""
    nothing: frozenset[frozenset[str]] = frozenset()
    if not operands:
        terms = frozenset([frozenset([node.token.extra])]) if node.type == "PYTHON_EXPR" else nothing
        return terms, {"ONE": True, "ZERO": False}.get(node.type)
    if len(operands) == 1:  # a sign: -1 takes the intercept out, and -A holds no term
        terms, intercept = operands[0]
        return (terms, intercept) if node.type == "+" else (nothing, None if intercept is None else not intercept)
    (left, first), (right, second) = operands
    if node.type in {"+", "-"}:  # "+ 1", "+ 0", "- 1" and "- 0" set the intercept; a 0 inside parentheses does not
        sets = second if second or node.args[1].type == "ZERO" else None
        intercept = first if sets is None else sets is (node.type == "+")
        return (left | right if node.type == "+" else left - right), intercept
    if node.type == "**":
        terms = left
        for _ in range(min(_exponent(node.args[1]) or 1, len(left)) - 1):
            terms |= {a | b for a in terms for b in left}
        return terms, None
    if node.type == "/":
        return left | {frozenset().union(*left) | b for b in right}, None
    crossed = frozenset(a | b for a in left for b in right)
    return (left | right | crossed if node.type == "*" else crossed), None


def _term_bound(root: ParseNode) -> tuple[int, frozenset[str]]:
    """Return a bound on the terms a formula's parse tree expands to, and the variables it names.

    Every term is a set of the variables, so there are at most 2**variables of them, and each
    operator bounds them from its operands': ``a:b`` at most a * b, ``a * b`` a + b + a * b, ``a / b``
    a + b (patsy adds one term for each of b's), and ``a ** n`` the (a + 1)**n - 1 products of up to n
    of a's terms. Each bound stops just past :data:`_MOST_TERMS_LISTED`, so the numbers stay small
    whatever the formula: past it, the formula is refused all the same.
    """
    *_, (_, _, bound) = _term_bounds(root)  # the root comes last
    return bound


#: A bound on the number of terms of a part of a formula, and the variables it names.
_Bound = tuple[int, frozenset[str]]


def _term_bounds(root: ParseNode) -> Iterator[tuple[ParseNode, list[_Bound], _Bound]]:
    """Yield each node of a parse tree after its operands, with their bounds and its own (:func:`_term_bound`)."""
    found: dict[int, _Bound] = {}
    stack = [(root, False)]
    while stack:  # each node after its operands, without recursion: a formula can nest thousands deep
        node, ready = stack.pop()
        if ready:
            operands = [found.pop(id(arg)) for arg in node.args]
            found[id(node)] = _node_bound(node, operands)
            yield node, operands, found[id(node)]
        else:
            stack += [(node, True), *((arg, False) for arg in node.args)]


def _node_bound(node: ParseNode, operands: list[tuple[int, frozenset[str]]]) -> tuple[int, frozenset[str]]:
    """Return :func:`_term_bound` of one node, from its operands' bounds and variables."""
    if node.type == "PYTHON_EXPR":
        return 1, frozenset([node.token.extra])
    if not node.args:  # a number, 0 or 1: the intercept, counted apart
        return 0, frozenset()
    names = frozenset().union(*(names for _, names in operands))
    most = min(2 ** min(len(names), 15), _MOST_TERMS_LISTED + 1)  # 2**15 is already past the most listed
    a = operands[0][0]
    b = operands[1][0] if len(operands) > 1 else 0
    power = _exponent(node.args[-1]) if node.type == "**" else None
    if node.type == "+" or len(operands) == 1:
        bound = a + b
    elif node.type == "-":
        bound = a
    elif node.type in {":", "*"}:
        bound = a * b + (a + b if node.type == "*" else 0)
    elif node.type == "/":
        bound = a + b
    elif power is not None:
        bound = (a + 1) ** min(power, len(names), 15) - 1  # with a >= 1, 15 factors make it past the most
    else:  # anything else: every subset of the variables
        bound = most
    return min(bound, most), names


def _exponent(node: ParseNode) -> int | None:
    """Return the whole number a ``**`` raises to, or ``None`` when it is not one written in digits."""
    text = "1" if node.type == "ONE" else node.token.extra if node.type == "NUMBER" else ""
    return int(text) if text.isdigit() else None
