"""Check that a result does not change with things it must not depend on.

A fitted model does not depend on the order of its rows. A p-value does not change when the response
is recorded in grams instead of kilograms, or when a constant is added to it. Coded and actual
settings give the same predictions. A test of one of these is three lines: change the data with one
of the functions below and hand both tables to ``assert_unchanged``::

    assert_unchanged(fit, runs, shuffle_rows(runs), read=lambda model: model.pvalues)
    assert_unchanged(fit, runs, scale_column(runs, "y", 1e6), read=lambda model: model.pvalues)

A quantity that does change, and by a known factor, is read with the factor taken out:
``read=lambda model: model.params / model.params.abs().max()``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd


def shuffle_rows(table: pd.DataFrame, *, seed: int = 0) -> pd.DataFrame:
    """Return *table* with its rows in another order, each row keeping its index label."""
    return table.iloc[np.random.default_rng(seed).permutation(len(table))]


def scale_column(table: pd.DataFrame, column: str, factor: float) -> pd.DataFrame:
    """Return *table* with *column* multiplied by *factor*: the same data in other units."""
    return table.assign(**{column: table[column] * factor})


def shift_column(table: pd.DataFrame, column: str, constant: float) -> pd.DataFrame:
    """Return *table* with *constant* added to *column*: the same data from another zero."""
    return table.assign(**{column: table[column] + constant})


def assert_unchanged(
    compute: Callable[[Any], Any],
    original: Any,  # noqa: ANN401
    changed: Any,  # noqa: ANN401
    *,
    read: Callable[[Any], Any] = lambda result: result,
    rtol: float = 1e-8,
    atol: float = 0.0,
) -> None:
    """Fail when *compute* gives one thing for *original* and another for *changed*.

    Parameters
    ----------
    compute : Callable
        The code under test: takes the data, returns a result.
    original, changed : Any
        The data, and the same data after a change the result must not depend on.
    read : Callable, optional
        Takes the numbers to compare out of a result, as anything ``numpy.asarray`` makes a float
        array of. By default the result itself.
    rtol, atol : float
        As in ``numpy.testing.assert_allclose``. The default allows the last half of a double's
        digits to differ, which is what a different order of the same sums costs.
    """
    before = np.asarray(read(compute(original)), dtype=float)
    after = np.asarray(read(compute(changed)), dtype=float)
    np.testing.assert_allclose(after, before, rtol=rtol, atol=atol, err_msg="the result changed with the data's form")


def canonical(result: Any, *, digits: int = 6, zero: float = 1e-9) -> Any:  # noqa: ANN401
    """Return a JSON-like *result* in a form that two results share when they hold the same numbers.

    A table whose rows come back in another order, from sums taken in another order, compares equal
    to the first; a table with one number changed, or with its numbers paired with other labels,
    does not. To that end:

    - every float is rounded to *digits* significant digits, and one that is not finite becomes ``None``;
    - a float below *zero* times the largest under the same key becomes 0.0: a residual sum of squares
      of 3e-12 beside one of 1e6 is rounding error, and differs from run to run. The scale is the
      key's own, so a small p-value beside a large sum of squares is kept;
    - lists of plain values of one length in one dict are columns of one table: they are joined row by
      row before anything is sorted, so each value stays with its label;
    - every list is then sorted.
    """
    scales: dict[str | None, float] = {}
    _sizes(result, None, scales)
    return _canonical(result, None, digits, {key: zero * size for key, size in scales.items()})


def _sizes(result: Any, key: str | None, scales: dict[str | None, float]) -> None:  # noqa: ANN401
    """Record, for each key of a JSON-like *result*, the largest finite float found under it."""
    if isinstance(result, dict):
        for name, value in result.items():
            _sizes(value, name, scales)
    elif isinstance(result, (list, tuple)):
        for item in result:
            _sizes(item, key, scales)
    elif isinstance(result, float) and np.isfinite(result):
        scales[key] = max(scales.get(key, 0.0), abs(result))


def _canonical(result: Any, key: str | None, digits: int, floors: dict[str | None, float]) -> Any:  # noqa: ANN401
    if isinstance(result, dict):
        return {name: _canonical(value, name, digits, floors) for name, value in sorted(_rows_joined(result).items())}
    if isinstance(result, (list, tuple)):
        items = (_canonical(item, key, digits, floors) for item in result)
        return sorted(items, key=lambda item: json.dumps(item, default=str))
    if isinstance(result, float):
        if not np.isfinite(result):
            return None
        return 0.0 if abs(result) <= floors.get(key, 0.0) else float(f"{result:.{digits}g}")
    return result


def _rows_joined(table: dict[str, Any]) -> dict[str, Any]:
    """Return *table* with its lists of values of one length joined into one list of rows, under their keys' names.

    Only lists of plain values are columns. A list of records carries its labels in each record, and joining it
    with a list that happens to have its length would pair things that do not belong together.
    """
    by_length: dict[int, list[str]] = {}
    for name, value in table.items():
        if isinstance(value, (list, tuple)) and value and not any(isinstance(v, (dict, list, tuple)) for v in value):
            by_length.setdefault(len(value), []).append(name)
    joined = dict(table)
    for names in by_length.values():
        if len(names) > 1:
            columns = [joined.pop(name) for name in names]
            joined[" + ".join(names)] = [dict(zip(names, row, strict=True)) for row in zip(*columns, strict=True)]
    return joined
