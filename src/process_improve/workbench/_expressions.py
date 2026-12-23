# (c) Kevin Dunn, 2010-2026. MIT License.
"""The expression language of a recipe's computed columns and row filters.

An expression is parsed with :mod:`ast` and walked, never evaluated as Python, so an
expression read from someone else's project file is data. The same walk gives the
value (:func:`evaluate`) and the pandas code that computes it (:func:`to_code`), so the
code a recipe writes does exactly what the recipe did, operation for operation.

Accepted: numbers, column names, ``+ - * / **``, one comparison (``< <= > >= == !=``)
against a number or a quoted text, over any number of lines, ``&``, ``|`` and ``~`` to combine conditions, and
the functions in :data:`FUNCTIONS`. ``and``, ``or`` and ``not`` combine conditions as a
reader expects (``Tmax1 > 290 and Mn < 30000``) and are written as pandas' ``&``, ``|``
and ``~``. Each side of one must itself be true or false on each row: a column of numbers is
refused, since pandas would combine it bit by bit (write ``status > 0``). A column name
that is not a Python identifier is written in back-ticks, as in :meth:`pandas.DataFrame.query`:
``` `Real coffee` * 2 ```.
"""

from __future__ import annotations

import ast
import functools
import io
import keyword
import math
import operator
import re
import tokenize
import unicodedata
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from process_improve.experiments._expression_text import one_line, refuse_unreadable

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

#: Longest expression accepted, which also bounds the depth of the parse.
MAX_EXPRESSION_LENGTH = 500

#: The functions an expression may call, each with one argument, and the code that calls it.
FUNCTIONS: dict[str, tuple[Callable[[Any], Any], str]] = {
    "abs": (np.abs, "np.abs"),
    "exp": (np.exp, "np.exp"),
    "log": (np.log, "np.log"),
    "log10": (np.log10, "np.log10"),
    "log1p": (np.log1p, "np.log1p"),
    "sign": (np.sign, "np.sign"),
    "sqrt": (np.sqrt, "np.sqrt"),
}

_BINARY: dict[type[ast.operator], tuple[Callable[[Any, Any], Any], str]] = {
    ast.Add: (operator.add, "+"),
    ast.Sub: (operator.sub, "-"),
    ast.Mult: (operator.mul, "*"),
    ast.Div: (operator.truediv, "/"),
    ast.Pow: (operator.pow, "**"),
    ast.BitAnd: (operator.and_, "&"),
    ast.BitOr: (operator.or_, "|"),
}
_UNARY: dict[type[ast.unaryop], tuple[Callable[[Any], Any], str]] = {
    ast.USub: (operator.neg, "-"),
    ast.UAdd: (operator.pos, "+"),
    ast.Invert: (operator.invert, "~"),
    ast.Not: (operator.invert, "~"),
}
# ``and`` / ``or`` bind after the comparisons, as a reader expects, and become pandas' ``&`` / ``|``.
_BOOLEAN: dict[type[ast.boolop], tuple[Callable[[Any, Any], Any], str]] = {
    ast.And: (operator.and_, "&"),
    ast.Or: (operator.or_, "|"),
}
_COMPARE: dict[type[ast.cmpop], tuple[Callable[[Any, Any], Any], str]] = {
    ast.Lt: (operator.lt, "<"),
    ast.LtE: (operator.le, "<="),
    ast.Gt: (operator.gt, ">"),
    ast.GtE: (operator.ge, ">="),
    ast.Eq: (operator.eq, "=="),
    ast.NotEq: (operator.ne, "!="),
}
#: The operations whose integer result can go past what its type holds, which numpy wraps round without an error.
_CAN_WRAP = frozenset({operator.add, operator.sub, operator.mul, operator.pow, operator.neg, np.abs})
#: The frames that the walks of an expression's tree put on the stack for each of its levels, writing it back included.
_FRAMES_A_LEVEL = 5
#: The operations that combine conditions, which on numbers would work bit by bit.
_COMBINES_CONDITIONS = (ast.And, ast.Or, ast.Not, ast.BitAnd, ast.BitOr, ast.Invert)
#: What to do where a comparison was meant to be made before the joining.
_PARENTHESES_ADVICE = "'&', '|' and '~' bind before a comparison, so put each comparison in parentheses"
#: What to do with a side of ``and`` or ``or`` that holds no column.
_SAME_ON_EVERY_ROW = "It is the same on every row: leave it out, or compare a column with it."
_QUOTED = re.compile(r"`([^`]*)`")
_PLACEHOLDER = "__column_{}__"


class Expression:
    """A parsed, checked expression over the columns of a table.

    Parameters
    ----------
    text : str
        The expression as typed.
    columns : Iterable[str] or None
        The columns it may name. ``None`` takes every name in the text as a column, as
        typed: what writing the code of an expression already checked against its
        table needs.

    Raises
    ------
    ValueError
        If the text is too long, does not parse, uses syntax outside the language, or
        names a column that is not in ``columns``.
    """

    def __init__(self, text: str, columns: Iterable[str] | None) -> None:
        if len(text) > MAX_EXPRESSION_LENGTH:
            raise ValueError(f"An expression may be at most {MAX_EXPRESSION_LENGTH} characters long.")
        self.text = text
        quoted: list[str] = []

        def placeholder(match: re.Match[str]) -> str:
            quoted.append(match.group(1))
            return _PLACEHOLDER.format(len(quoted) - 1)

        source = one_line(_QUOTED.sub(placeholder, text)).strip()  # a back-ticked name keeps its white space
        with refuse_unreadable(text, frames_a_level=_FRAMES_A_LEVEL):
            try:
                self._tree = ast.parse(source, mode="eval").body
            except SyntaxError as error:
                raise ValueError(f"The expression {text!r} does not parse: {error.msg}.") from None
        # Python's parser writes every identifier in its NFKC form, so a plain name is
        # matched on that form; a back-ticked name is matched exactly as written.
        known = list(columns) if columns is not None else [*_typed_names(source), *quoted]
        lookup = {unicodedata.normalize("NFKC", name): name for name in known}
        lookup.update({_PLACEHOLDER.format(i): name for i, name in enumerate(quoted)})
        self._names = lookup
        self._quoted = quoted
        self._known = set(known)
        with refuse_unreadable(text, frames_a_level=_FRAMES_A_LEVEL):
            self.columns = self._check(self._tree)

    def _check(self, node: ast.expr, *, text_allowed: bool = False) -> list[str]:
        """Return the columns ``node`` names, in order, refusing anything outside the language.

        ``text_allowed`` admits a quoted text, which only the right side of a comparison may be.
        """
        if isinstance(node, ast.Constant) and (
            _is_number(node.value) or (text_allowed and isinstance(node.value, str))
        ):
            return []
        if isinstance(node, ast.Name):
            return [self._column(node.id)]
        if isinstance(node, ast.Compare) and len(node.ops) > 1:
            raise ValueError(
                f"{self.text!r} chains comparisons. Join them with 'and' or 'or', for example "
                "'Tmax1 > 290 and Mn < 30000', or put each one in parentheses."
            )
        if isinstance(node, ast.Compare) and any(
            isinstance(part, ast.Constant) and isinstance(part.value, str)
            for side in (node.left, *node.comparators)
            for join in _joins(side)
            for part in ast.iter_child_nodes(join)
        ):  # lot == 'a' & t: Python reads lot == ('a' & t)
            raise ValueError(f"{self.text!r} joins a text to a condition. {_PARENTHESES_ADVICE}, and then join them.")
        operation = _operation(node)
        if operation is None:
            raise ValueError(f"{self._shown(node)!r} is not allowed in an expression; see the expression language.")
        children = operation[2]
        compared = isinstance(node, ast.Compare)
        return [
            name for i, child in enumerate(children) for name in self._check(child, text_allowed=compared and i == 1)
        ]

    def _shown(self, node: ast.expr) -> str:
        """Return the text of ``node``, with its column names as typed."""
        return re.sub(r"__column_(\d+)__", lambda m: f"`{self._quoted[int(m.group(1))]}`", ast.unparse(node))

    def _column(self, parsed: str) -> str:
        name = self._names.get(parsed)
        if name is None or name not in self._known:
            missing = name if name is not None else parsed
            raise ValueError(f"The expression names {missing!r}, which is not a column.")
        return name

    def evaluate(self, frame: pd.DataFrame, *, bitwise: bool = False) -> Any:  # noqa: ANN401 - a Series, or a number for a constant expression
        """Return the expression's value over ``frame``: a Series, one value per row.

        ``bitwise`` lets ``&``, ``|`` and ``~`` work on the bits of integers, as the rules of
        :func:`~process_improve.experiments.covering_array` do. A recipe's steps refuse it.

        Raises
        ------
        ValueError
            If a sum, difference, product, power, negation or ``abs`` of integers goes past what their type
            holds (2**63 for 64-bit integers), which numpy would wrap round to a wrong number, or works signed and
            unsigned 64-bit integers past 2**53 together, which numpy does in floats that round them. If a side
            of ``and``, ``or``, ``not``, ``&``, ``|`` or ``~`` is not true or false on each row.
        """
        with refuse_unreadable(self.text, frames_a_level=_FRAMES_A_LEVEL):
            self._bitwise = bitwise
            return self._value(self._tree, frame)

    def _value(self, node: ast.expr, frame: pd.DataFrame) -> Any:  # noqa: ANN401
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return frame[self._names[node.id]]
        function, _, children = cast("_Operation", _operation(node))  # _check admitted it
        operands = [self._value(child, frame) for child in children]
        if not self._bitwise and isinstance(getattr(node, "op", None), _COMBINES_CONDITIONS):
            for child, operand in zip(children, operands, strict=True):
                if not is_condition(operand):
                    raise self._not_a_condition(child, self._condition_advice(node, child, operand, frame))
        try:
            result = _computed(function, operands)
            past = _past_limits(function, operands, result) if function in _CAN_WRAP else ""
        except OverflowError:  # a constant past 64 bits, which pandas cannot put beside a column
            past = "goes past what 64-bit numbers hold. Write the numbers in smaller units"
        if past:
            raise ValueError(f"{self._shown(node)!r} {past}.")
        return result

    def _not_a_condition(self, node: ast.expr, advice: str) -> ValueError:
        return ValueError(
            f"{self._shown(node)!r} in {self.text!r} is not a condition: it must be true or false on each row to be "
            f"combined with others. {advice}"
        )

    def _condition_advice(self, node: ast.expr, child: ast.expr, operand: object, frame: pd.DataFrame) -> str:
        """Say what to write in place of ``child``, a side of ``node`` that is not a condition."""
        for outer in ast.walk(self._tree):  # t > 1 & s: Python reads t > (1 & s)
            if isinstance(outer, ast.Compare) and node in [*_joins(outer.left), *_joins(outer.comparators[0])]:
                return self._regrouped(outer, frame)
        if isinstance(child, ast.Constant):
            beside = cast("_Operation", _operation(node))[2]
            joined_by_or = isinstance(getattr(node, "op", None), (ast.Or, ast.BitOr))
            for other in beside if joined_by_or else ():  # t == 1 or 2: another value for the comparison beside it
                if isinstance(other, ast.Compare) and isinstance(other.ops[0], ast.Eq):
                    compared = ast.Compare(other.left, other.ops, [child])
                    return f"Compare it with a value, as in ({self._shown(compared)})"
        if not isinstance(operand, pd.Series):
            return _SAME_ON_EVERY_ROW
        return f"Compare it with a value, as in {self._as_condition(child, operand)}"

    def _regrouped(self, outer: ast.Compare, frame: pd.DataFrame) -> str:
        """Say how to write ``outer``, a side of which joins conditions, with its comparison made before the joining."""
        left, right = outer.left, outer.comparators[0]
        last = bool(_joins(left))  # s & t > 1 compares the last of the parts it joins, and t > 1 & s the first
        side, other = (left, right) if last else (right, left)
        if _joins(other):
            return f"{_PARENTHESES_ADVICE}, and then join them."
        another_value = isinstance(outer.ops[0], ast.Eq) and not any(
            isinstance(join, ast.BinOp) and isinstance(join.op, ast.BitAnd) for join in _joins(side)
        )

        def compared(node: ast.expr) -> str:
            sides = (node, right) if last else (left, node)
            return f"({self._shown(ast.Compare(sides[0], outer.ops, [sides[1]]))})"

        def written(node: ast.expr, *, at_edge: bool) -> str:
            if node in _joins(side):
                if isinstance(node, ast.UnaryOp):
                    return f"~{written(node.operand, at_edge=at_edge)}"
                node = cast("ast.BinOp", node)
                parts = [
                    written(node.left, at_edge=at_edge and not last),
                    written(node.right, at_edge=at_edge and last),
                ]
                text = f" {_BINARY[type(node.op)][1]} ".join(parts)
                return text if node is side else f"({text})"
            if at_edge:
                return compared(node)
            if isinstance(node, ast.Constant):
                if another_value:  # t == 1 | 2
                    return compared(node)
                raise self._not_a_condition(node, _SAME_ON_EVERY_ROW)
            return self._as_condition(node, self._value(node, frame))

        return f"{_PARENTHESES_ADVICE}: {written(side, at_edge=True)}"

    def _as_condition(self, node: ast.expr, value: object) -> str:
        """Write ``node`` as a condition, in parentheses: itself, or a comparison with a value of its own kind."""
        shown = self._shown(node)
        if is_condition(value):
            return f"({shown})"
        if isinstance(value, pd.Series) and not pd.api.types.is_numeric_dtype(value):
            known = [entry for entry in value if isinstance(entry, (str, bool))]
            if not known:  # dates, or nothing at all: no value to show that the reader could mean
                raise self._not_a_condition(node, "Compare it with a value of its own kind.")
            text = python_literal(str(known[0])) if isinstance(known[0], str) else "1"  # 1 is True
            return f"({shown} == {text})"
        return f"({shown} > 0)"

    def to_code(self, frame: str = "df") -> str:
        """Return the pandas code that computes the expression over the table named ``frame``.

        Every operation is parenthesized, so the code groups exactly as the parse did.
        """
        with refuse_unreadable(self.text, frames_a_level=_FRAMES_A_LEVEL):
            return self._code(self._tree, frame)

    def _code(self, node: ast.expr, frame: str) -> str:
        if isinstance(node, ast.Constant):
            return python_literal(node.value)
        if isinstance(node, ast.Name):
            return f"{frame}[{python_literal(self._names[node.id])}]"
        _, write, children = cast("_Operation", _operation(node))  # _check admitted it
        return write([self._code(child, frame) for child in children])


#: An operation: the function that computes it, how its code joins its operands' code, and its operands.
_Operation = tuple["Callable[..., Any]", "Callable[[list[str]], str]", list[ast.expr]]


def _joins(node: ast.expr) -> list[ast.expr]:
    """Return the operations at and below ``node`` that join conditions with ``&``, ``|`` or ``~``, up to any other."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
        return [node, *_joins(node.operand)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr)):
        return [node, *_joins(node.left), *_joins(node.right)]
    return []


def _operation(node: ast.expr) -> _Operation | None:
    """Return the operation at ``node``, or None when the language has no such operation."""
    fn: Callable[..., Any]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        fn, symbol = _BINARY[type(node.op)]
        return fn, lambda c: f"({c[0]} {symbol} {c[1]})", [node.left, node.right]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        fn, symbol = _UNARY[type(node.op)]
        return fn, lambda c: f"({symbol}{c[0]})", [node.operand]
    if isinstance(node, ast.BoolOp) and type(node.op) in _BOOLEAN:
        fn, symbol = _BOOLEAN[type(node.op)]
        return lambda *v: functools.reduce(fn, v), lambda c: "(" + f" {symbol} ".join(c) + ")", list(node.values)
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
        fn, symbol = _COMPARE[type(node.ops[0])]
        return fn, lambda c: f"({c[0]} {symbol} {c[1]})", [node.left, node.comparators[0]]
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in FUNCTIONS
        and len(node.args) == 1
        and not node.keywords
    ):
        fn, name = FUNCTIONS[node.func.id]
        return fn, lambda c: f"{name}({c[0]})", [node.args[0]]
    return None


def is_condition(value: object) -> bool:
    """Return whether ``value`` is a condition: a Series that is true or false on each row."""
    return isinstance(value, pd.Series) and pd.api.types.is_bool_dtype(value)


def _integer_info(value: object) -> np.iinfo | None:
    """Return the limits of ``value``'s integer type, or None when it is not of a fixed-width integer type."""
    dtype = getattr(value, "dtype", None)
    dtype = getattr(dtype, "numpy_dtype", dtype)  # a nullable Int64 column is worked in int64
    return np.iinfo(dtype) if isinstance(dtype, np.dtype) and np.issubdtype(dtype, np.integer) else None


def _computed(function: Callable[..., Any], operands: list[Any]) -> Any:  # noqa: ANN401
    """Return ``function`` of ``operands``, refusing a power of two constants past 64 bits before Python works it.

    Python's integers do not wrap, but ``9 ** 9 ** 8`` would take minutes to work out.
    """
    if function is operator.pow and all(isinstance(operand, int) for operand in operands):
        base, exponent = operands
        if abs(base) > 1 and exponent * math.log2(abs(base)) > 64:  # past the widest integers numpy has
            raise OverflowError
    return function(*operands)


def _past_limits(function: Callable[..., Any], operands: list[Any], result: Any) -> str:  # noqa: ANN401
    """Return how ``function`` of ``operands`` goes past what ``result``'s type holds, or "" when it does not."""
    if (info := _integer_info(result)) is not None:
        if not _wraps(function, operands, info):
            return ""
        if info.min < 0:
            return (
                f"goes past what {info.bits}-bit numbers hold, so it would wrap round to a wrong number. "
                "Write the numbers in smaller units"
            )
        return (
            f"goes outside what {info.bits}-bit unsigned numbers hold, 0 to {info.max:,}, so it would wrap round to "
            "a wrong number"
        )
    if _kind(result) == "f" and all(_kind(operand) in ("i", "u") for operand in operands):
        # numpy works int64 with uint64 in floats, which hold integers exactly only up to 2**53
        sizes = [np.abs(np.atleast_1d(np.asarray(_as_float(value), dtype=float))) for value in (*operands, result)]
        if any(np.any(size > 2.0**53) for size in sizes):
            return (
                "works signed and unsigned 64-bit numbers together, which numpy does in floats that round numbers "
                "past 2**53. Write the numbers in smaller units"
            )
    return ""


def _kind(value: object) -> str:
    """Return the numpy kind of ``value``'s type: "i" and "u" for integers, booleans among them; "f" for floats."""
    if isinstance(value, int):
        return "i"
    if isinstance(value, float):
        return "f"
    dtype = getattr(value, "dtype", None)
    dtype = getattr(dtype, "numpy_dtype", dtype)
    return dtype.kind if isinstance(dtype, np.dtype) else ""


def _wraps(function: Callable[..., Any], operands: list[Any], info: np.iinfo) -> bool:
    """Return whether ``function`` of integer ``operands`` goes past ``info``'s limits, on any row.

    Worked in floats, a value is off by less than a millionth of a millionth of the sizes it is made of
    (``slack``), a power of up to a thousand included; a larger power of 2 or more is infinite. That settles every
    row not that close to a limit. Python's integers, which do not wrap, settle the rows that are.
    """
    low, high = float(info.min), float(info.max) + 1
    floats = [_as_float(operand) for operand in operands]
    with np.errstate(all="ignore"):
        value = np.atleast_1d(np.asarray(function(*floats), dtype=float))
        size = np.abs(value)
        if info.min < 0 and size[~np.isnan(size)].max(initial=0) < high * (1 - 1e-6):
            return False  # far inside, whatever the slack: the usual case, settled with the least work
        slack = 1e-12 * (size + sum(np.abs(np.asarray(f, dtype=float)) for f in floats))
        if np.any(np.isinf(value) | (value + slack < low) | (value - slack >= high)):
            return True
        close = ~np.isnan(value) & ((value - slack < low) | (value + slack >= high))
    if not close.any():
        return False
    rows = np.flatnonzero(close)
    exactly = abs if function is np.abs else function  # np.abs would take a Python integer back to 64 bits
    exact = exactly(*(_as_python(o.iloc[rows] if isinstance(o, pd.Series) else o) for o in operands))
    values = exact.dropna() if isinstance(exact, pd.Series) else [exact]
    return any(not info.min <= int(value) <= info.max for value in values)


def _as_float(value: Any) -> Any:  # noqa: ANN401 - a Series or a number
    return value.astype(float) if isinstance(value, pd.Series) else np.float64(value)


def _as_python(value: Any) -> Any:  # noqa: ANN401 - a Series or a number
    if isinstance(value, pd.Series):
        return value.astype(object)
    return int(value) if isinstance(value, np.integer) else value


def _typed_names(source: str) -> list[str]:
    """Return the names in ``source`` as typed, before the parser rewrites them in NFKC form.

    Called only after ``ast.parse`` accepted ``source``, so the tokenizer cannot fail on it.
    """
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    return [t.string for t in tokens if t.type == tokenize.NAME and not keyword.iskeyword(t.string)]


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def python_literal(value: object) -> str:
    """Return ``value`` as Python source: text in double quotes where it can be, numbers exactly."""
    if isinstance(value, str):
        text = repr(value)
        if text.startswith("'") and '"' not in value:
            return f'"{text[1:-1]}"'
        return text
    if isinstance(value, list | tuple):
        items = ", ".join(python_literal(v) for v in value)
        return f"({items},)" if isinstance(value, tuple) and len(value) == 1 else f"[{items}]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{python_literal(k)}: {python_literal(v)}" for k, v in value.items()) + "}"
    if isinstance(value, float) and not np.isfinite(value):
        return f"float({str(value)!r})"
    return repr(value)
