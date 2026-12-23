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
from collections.abc import Callable, Iterator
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

    Every float is rounded to *digits* significant digits, a float below *zero* times the largest in
    the result becomes 0.0 (a residual of 3e-12 beside a total of 1e6 is rounding error, and differs
    from run to run), a value that is not finite becomes ``None``, and every list is sorted. A table
    whose rows come back in another order, from sums taken in another order, then compares equal.
    """
    sizes = [abs(value) for value in _floats(result) if np.isfinite(value)]
    return _canonical(result, digits, zero * max(sizes, default=0.0))


def _floats(result: Any) -> Iterator[float]:  # noqa: ANN401
    """Yield each float in a JSON-like *result*."""
    if isinstance(result, dict):
        result = list(result.values())
    if isinstance(result, (list, tuple)):
        for item in result:
            yield from _floats(item)
    elif isinstance(result, float):
        yield result


def _canonical(result: Any, digits: int, floor: float) -> Any:  # noqa: ANN401
    if isinstance(result, dict):
        return {key: _canonical(value, digits, floor) for key, value in sorted(result.items())}
    if isinstance(result, (list, tuple)):
        return sorted(
            (_canonical(item, digits, floor) for item in result), key=lambda item: json.dumps(item, default=str)
        )
    if isinstance(result, float):
        if not np.isfinite(result):
            return None
        return 0.0 if abs(result) <= floor else float(f"{result:.{digits}g}")
    return result
