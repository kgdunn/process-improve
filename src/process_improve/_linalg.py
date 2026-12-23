"""(c) Kevin Dunn, 2010-2026. MIT License.

Small numerical-linear-algebra guards shared across the package.

``np.linalg.inv`` does not raise on an ill-conditioned (near-singular) matrix:
it returns overflow-driven garbage. These helpers detect singular and
ill-conditioned matrices up front so callers can either fail with a clear
message or fall back to a pseudo-inverse, instead of silently propagating
``inf``/``nan`` into a fitted model or a plot.
"""

from __future__ import annotations

import contextlib
import threading
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np

from process_improve._warnings import user_stacklevel

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import ArrayLike

#: A matrix whose 2-norm condition number exceeds this is treated as singular.
#: ``1 / eps`` (~4.5e15) is the standard threshold beyond which a double-precision
#: solve has effectively no significant digits left.
DEFAULT_COND_LIMIT: float = 1.0 / np.finfo(float).eps


#: The relative size below which a quantity computed from data is rounding error: the square root of
#: machine epsilon (about 1.5e-8), half of the sixteen digits a double carries.
DEFAULT_RTOL: float = float(np.sqrt(np.finfo(float).eps))


class IllConditionedWarning(UserWarning):
    """A matrix was inverted near singularity: few digits of what is computed from its inverse are right."""


def relative_tolerance(relative_to: ArrayLike, *, rtol: float = DEFAULT_RTOL) -> float:
    """Return the size below which a quantity is rounding error, in the units of *relative_to*.

    An absolute threshold such as ``1e-8`` is a different test for a response in tonnes and for the
    same response in milligrams, so a result that uses one changes with the units of the data.
    This threshold is a fraction of the largest value in the data it is compared with, and so
    moves with the units.

    Parameters
    ----------
    relative_to : array-like
        The data that set the scale: the values the quantity was computed from, or is compared
        with. Values that are not finite are passed over.
    rtol : float, default :data:`DEFAULT_RTOL`
        The fraction of the largest absolute value of *relative_to* that counts as rounding error.

    Returns
    -------
    float
        ``rtol`` times the largest finite absolute value of *relative_to*; 0.0 when there is none,
        so that only an exact zero is then rounding error.
    """
    sizes = np.abs(np.asarray(relative_to, dtype=float))
    sizes = sizes[np.isfinite(sizes)]
    return rtol * float(sizes.max()) if sizes.size else 0.0


def is_negligible(values: ArrayLike, relative_to: ArrayLike, *, rtol: float = DEFAULT_RTOL) -> Any:  # noqa: ANN401
    """Say which of *values* are zero to rounding error, at the scale of *relative_to*.

    Use it in place of ``np.allclose(values, 0)`` or ``abs(value) < 1e-8``, which compare with an
    absolute threshold and so change their answer when the data change units.

    Parameters
    ----------
    values : array-like
        The quantities to test. A value that is not finite is never negligible.
    relative_to : array-like
        The data that set the scale; see :func:`relative_tolerance`.
    rtol : float, default :data:`DEFAULT_RTOL`
        The fraction of the scale that counts as rounding error.

    Returns
    -------
    numpy.ndarray or numpy.bool_
        True where the absolute value is at or below the tolerance, in the shape of *values*.
    """
    return np.abs(np.asarray(values, dtype=float)) <= relative_tolerance(relative_to, rtol=rtol)


def _condition_number(matrix: np.ndarray) -> float:
    """Return the 2-norm condition number of *matrix*; infinity when it is not square or not finite."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.all(np.isfinite(matrix)):
        return float("inf")
    condition = float(np.linalg.cond(matrix))
    return condition if np.isfinite(condition) else float("inf")


def is_singular(matrix: np.ndarray, *, cond_limit: float = DEFAULT_COND_LIMIT) -> bool:
    """Return True if *matrix* is non-square, non-finite, singular, or ill-conditioned.

    Parameters
    ----------
    matrix:
        The matrix to test. Coerced to a float array.
    cond_limit:
        Condition-number threshold; above this the matrix is considered
        numerically singular. Defaults to :data:`DEFAULT_COND_LIMIT`.
    """
    return _beyond(_condition_number(np.asarray(matrix, dtype=float)), cond_limit)


def _beyond(condition: float, cond_limit: float) -> bool:
    """Say whether *condition* is past *cond_limit*; an infinite one is, whatever the limit."""
    return not np.isfinite(condition) or condition > cond_limit


def safe_inverse(
    matrix: np.ndarray,
    *,
    what: str = "matrix",
    cond_limit: float = DEFAULT_COND_LIMIT,
    warn_above: float | None = None,
) -> np.ndarray:
    """Invert *matrix*, raising a clear error if it is singular or ill-conditioned.

    For a well-conditioned matrix this returns exactly ``np.linalg.inv(matrix)``
    (no numerical change versus a bare ``inv``). For a singular or
    ill-conditioned matrix it raises :class:`numpy.linalg.LinAlgError` with an
    actionable message instead of returning ``inf``/``nan`` garbage.

    Parameters
    ----------
    matrix:
        The square matrix to invert.
    what:
        Human-readable description of the matrix, used in the error message.
    cond_limit:
        Condition-number threshold; see :func:`is_singular`.
    warn_above:
        A lower condition number from which the inverse is returned with an
        :class:`IllConditionedWarning`. *cond_limit* refuses only a matrix with no correct digit
        left; a caller that reports standard errors, intervals or p-values from the inverse
        passes the condition number above which too few digits are left for those (``1e10``
        leaves about six). The default gives no warning.

    Raises
    ------
    numpy.linalg.LinAlgError
        If *matrix* is non-square, non-finite, singular, or ill-conditioned.
    """
    a = np.asarray(matrix, dtype=float)
    condition = _condition_number(a)
    if _beyond(condition, cond_limit):
        raise np.linalg.LinAlgError(
            f"{what} is singular or ill-conditioned (condition number exceeds "
            f"{cond_limit:.2e}); cannot invert reliably. Likely causes, in the "
            "order worth checking: exactly or near-exactly collinear columns "
            "(a duplicated variable, a column that is a sum of others, a "
            "one-hot set that includes every level); a constant or all-missing "
            "column; a component count that has exhausted the variance left in "
            "the deflated block; or values spanning so many orders of magnitude "
            "that the cross-product loses precision (center and scale first). "
            "Reduce the number of components/terms or remove the offending "
            "columns."
        )
    if warn_above is not None and condition > warn_above:
        warnings.warn(
            f"{what} is ill-conditioned (condition number {condition:.1e}): about "
            f"{max(0, round(16 - np.log10(condition)))} of a double's 16 digits are left in what is computed from its "
            "inverse. The usual causes are columns that are nearly collinear, and columns on very different scales "
            "(center and scale them first).",
            IllConditionedWarning,
            stacklevel=user_stacklevel(),
        )
    return np.linalg.inv(a)


#: The limit of the blocks under :func:`one_blas_thread` now running, and how many there are.
_ONE_THREAD: dict[str, Any] = {"lock": threading.Lock(), "running": 0, "limit": None}


@contextlib.contextmanager
def one_blas_thread() -> Iterator[None]:
    """Run a block with BLAS on one thread, for searches made of many products of small matrices.

    Waking BLAS's thread pool for each small product costs more than the arithmetic. The limit is the
    process's, not the calling thread's: while a block runs, every thread of the process has one
    BLAS thread. Blocks that overlap, in an MCP server's worker threads say, share one limit, and the
    process gets back the count it had before the first of them when the last one ends; two
    ``threadpool_limits`` of their own would restore out of order and leave one thread for good.
    """
    # Imported here: the browser app loads the modules that use this before threadpoolctl is installed.
    from threadpoolctl import threadpool_limits  # noqa: PLC0415

    with _ONE_THREAD["lock"]:
        if _ONE_THREAD["running"] == 0:
            _ONE_THREAD["limit"] = threadpool_limits(limits=1, user_api="blas")
        _ONE_THREAD["running"] += 1
    try:
        yield
    finally:
        with _ONE_THREAD["lock"]:
            _ONE_THREAD["running"] -= 1
            if _ONE_THREAD["running"] == 0:
                _ONE_THREAD["limit"].restore_original_limits()
                _ONE_THREAD["limit"] = None
