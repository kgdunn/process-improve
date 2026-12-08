"""Orthogonal arrays of mixed levels built from difference schemes, for main-effects plans.

A difference scheme ``D(r, c, s)`` is a table of ``r`` rows and ``c`` columns of the elements of a
group of order ``s`` in which, for every two columns, the differences of their entries row by row
hold each element of the group ``r / s`` times. Developed, it is an orthogonal array of ``r s``
runs: run ``(i, g)``, for row ``i`` of the scheme and element ``g`` of the group, has level
``d[i, j] + g`` in column ``j``, and level ``i`` in one more column of ``r`` levels. Every two of
its columns show each combination of their levels equally often, because the differences of the
scheme are balanced.

Two changes keep every two columns orthogonal, and turn the developed array into the one the
factors need:

- A column of ``m`` levels is replaced by the columns of an orthogonal array of ``m`` runs, its
  level ``u`` by that array's run ``u`` (expansive replacement): a column of 12 levels by a 3 x 4
  full factorial, or one of 4 levels by three two-level columns.
- A column of ``s`` levels serves a factor of ``t`` levels when ``t`` divides ``s``: its levels
  are merged in groups of ``s / t``.

The schemes over Z_3, Z_5 and Z_2 x Z_2 and the array of 28 runs below were found by a computer
search; the tests check every one. The schemes over Z_2 are Hadamard matrices, and the scheme
``D(q, q, q)`` of a prime power ``q`` is the multiplication table of the field GF(q).

References
----------
Hedayat, A. S., Sloane, N. J. A. and Stufken, J. (1999). *Orthogonal Arrays: Theory and
Applications*. Springer. Chapter 6 (difference schemes) and chapter 9 (mixed orthogonal arrays).
"""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import linear_sum_assignment

from process_improve.experiments._finite_fields import _field_tables, hadamard_matrix, prime_power
from process_improve.experiments._orthogonal_arrays import ORTHOGONAL_ARRAY_NAMES, orthogonal_array

if TYPE_CHECKING:
    from collections.abc import Iterator

#: Difference schemes ``D(r, r, s)`` keyed by ``(r, s)``: one row of the scheme per line. The group
#: is the additive group of GF(s): Z_s for a prime ``s``, and for ``s = 4`` Z_2 x Z_2, whose addition
#: is the bitwise exclusive or.
_SCHEMES: dict[tuple[int, int], str] = {
    (6, 3): """
        000000
        001221
        012120
        010212
        022011
        021102
    """,
    (8, 4): """
        00000000
        00122133
        01210323
        01332210
        02313102
        02231031
        03021312
        03103221
    """,
    (10, 5): """
        0000000000
        0012343412
        0144233120
        0102421334
        0231241043
        0243114302
        0321034214
        0330412421
        0423320141
        0414102233
    """,
    (12, 3): """
        000000000000
        002120102211
        000112221012
        002211011220
        011021220210
        012200221101
        012012100122
        011102012202
        020101122120
        021010212021
        020222010111
        021221101002
    """,
    (12, 4): """
        000000000000
        002321112033
        003132223011
        011231230230
        010112032323
        013302311202
        023313120120
        022030131312
        021223013301
        031200322113
        032011303221
        030123201132
    """,
}

#: One 7-level column (the first digit) and twelve 2-level columns in 28 runs. No difference scheme
#: gives it: 28 runs are 14 x 2, and a scheme of two levels needs a multiple of 4 rows.
_SEVEN_AND_TWELVE_TWOS = """
    0111111111111 0110001100110 0001110011001 0000000000000 1110110100101 1110101011000 1001011001010
    1001000110111 2111010011100 2100101000011 2001101110100 2010010101011 3101011110010 3100110001110
    3011100000101 3010001111001 4111000101000 4101011000101 4010111010011 4000100111110 5101101101001
    5100000011111 5011110100010 5010011010100 6100110110000 6111000010011 6011101001110 6000011101101
"""

#: More than any whole cost, so an assignment that uses it is one that cannot be made.
_CANNOT = 10**9


def _table(text: str) -> np.ndarray:
    """Return a table written as one line of digits per row."""
    return np.array([[int(digit) for digit in row] for row in text.split()])


def _addition(s: int) -> np.ndarray:
    """Return the addition table of GF(s), its elements labeled as :func:`_field_tables` labels them."""
    _, subtract = _field_tables(s)
    return subtract[:, subtract[0]]  # a - (0 - b) = a + b


def difference_schemes(n: int) -> Iterator[tuple[str, np.ndarray, int]]:
    """Yield ``(name, scheme, s)`` for each difference scheme here whose developed array has ``n`` runs."""
    for (r, s), text in _SCHEMES.items():
        if r * s == n:
            yield f"D({r}, {r}, {s})", _table(text), s
    r = n // 2
    if n % 8 == 0 and (hadamard := hadamard_matrix(r)) is not None:
        yield f"D({r}, {r}, 2) from a Hadamard matrix", (hadamard[0] < 0).astype(np.int64), 2
    q = math.isqrt(n)
    if q * q == n and prime_power(q) is not None:
        yield f"D({q}, {q}, {q}) from multiplication in GF({q})", _field_tables(q)[0], q


def developed(scheme: np.ndarray, s: int) -> np.ndarray:
    """Return the orthogonal array of ``r s`` runs a difference scheme gives: the ``r``-level column first."""
    r, c = scheme.shape
    group = np.arange(s)
    runs = _addition(s)[scheme[:, None, :], group[None, :, None]].reshape(r * s, c)
    return np.column_stack([np.repeat(np.arange(r), s), runs])


def _parents(n: int) -> Iterator[tuple[str, np.ndarray]]:
    """Yield the orthogonal arrays of ``n`` runs that the factors' columns are taken from."""
    for name in ORTHOGONAL_ARRAY_NAMES:
        if int(name[1 : name.index("(")]) == n:
            yield name, orthogonal_array(name)
    for name, scheme, s in difference_schemes(n):
        yield name, developed(scheme, s)
    if n == 28:
        yield "a stored array of one 7-level and twelve 2-level columns", _table(_SEVEN_AND_TWELVE_TWOS)


def _factorizations(m: int, least: int = 2) -> list[tuple[int, ...]]:
    """Return every way to write ``m`` as a product of whole numbers from ``least`` up, in rising order."""
    found: list[tuple[int, ...]] = [(m,)] if m >= least else []
    for first in range(least, math.isqrt(m) + 1):
        if m % first == 0:
            found += [(first, *rest) for rest in _factorizations(m // first, first)]
    return found


def _small_arrays(m: int) -> list[tuple[str, np.ndarray]]:
    """Return the orthogonal arrays of ``m`` runs that can replace a column of ``m`` levels.

    The full factorial of each way to write ``m`` as a product of two or more level counts, and
    each stored array of ``m`` runs.
    """
    arrays = [
        (" x ".join(map(str, sizes)) + " full factorial", np.array(list(itertools.product(*map(range, sizes)))))
        for sizes in _factorizations(m)
        if len(sizes) > 1
    ]
    return arrays + [(name, orthogonal_array(name)) for name in ORTHOGONAL_ARRAY_NAMES if name.startswith(f"L{m}(")]


def _replaced(array: np.ndarray) -> Iterator[tuple[np.ndarray, list[str]]]:
    """Yield ``array`` with some of its columns replaced by small arrays, and what was replaced.

    For each level count, the first ``k`` columns of that count are replaced by the same small array
    (or none is). shortcut: one small array per level count, enough for the sizes tested; mix them
    when a size needs two kinds of replacement of one level count.
    """
    n_levels = array.max(axis=0) + 1
    groups = {int(levels): np.flatnonzero(n_levels == levels) for levels in np.unique(n_levels)}
    choices = [
        [(levels, None, 0)]
        + [(levels, small, k) for small in _small_arrays(levels) for k in range(1, len(columns) + 1)]
        for levels, columns in groups.items()
    ]
    for combination in itertools.product(*choices):
        kept, added, notes = np.ones(array.shape[1], dtype=bool), [], []
        for levels, small, k in combination:
            if small is None:
                continue
            columns = groups[levels][:k]
            kept[columns] = False
            added += [small[1][array[:, column]] for column in columns]
            notes.append(f"{k} column{'s' * (k > 1)} of {levels} levels replaced by the {small[0]}")
        yield np.column_stack([array[:, kept], *added]), notes


def _assigned(column_levels: np.ndarray, n_levels: list[int]) -> np.ndarray | None:
    """Return the column each factor takes, a column of ``s`` levels for ``t`` when ``t`` divides ``s``; or None.

    Among the assignments that can be made, the one that merges the fewest levels.
    """
    if len(n_levels) > len(column_levels):
        return None
    cost = np.array([[s - t if s % t == 0 else _CANNOT for s in column_levels] for t in n_levels])
    factors, columns = linear_sum_assignment(cost)
    return None if cost[factors, columns].max() >= _CANNOT else columns


def constructed_array(n: int, n_levels: list[int]) -> tuple[np.ndarray, str] | None:
    """Return each run's level of each factor, from 0, in an orthogonal array of ``n`` runs, and how it was built.

    Parameters
    ----------
    n : int
        The number of runs.
    n_levels : list[int]
        The number of levels of each factor.

    Returns
    -------
    tuple[np.ndarray, str] or None
        The levels, one row per run and one column per factor, and the construction; ``None`` when
        no array here fits the factors.
    """
    for name, parent in _parents(n):
        for array, notes in _replaced(parent):
            column_levels = array.max(axis=0) + 1
            columns = _assigned(column_levels, n_levels)
            if columns is not None:
                merge = column_levels[columns] // np.array(n_levels)
                merged = int((merge > 1).sum())
                merges = [f"the levels of {merged} column{'s' * (merged > 1)} merged"] if merged else []
                return array[:, columns] // merge, "; ".join([name, *notes, *merges])
    return None
