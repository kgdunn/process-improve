"""(c) Kevin Dunn, 2010-2026. MIT License.

The ``stacklevel`` that points a warning at the caller's line, for every warning the package raises.

It sits at the top of the package, and imports nothing from it, so that any module can import it
at module level: ``multivariate`` imports ``experiments``, so a helper kept in ``multivariate``
could be reached from ``experiments`` only by an import inside each function.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

#: The packages a warning must not point into: this one, scikit-learn, whose ``_fit_context``
#: wraps ``fit``, and mutmut, whose trampoline calls each function that the nightly mutation run
#: mutates (#1092). A frame is read by its module's name, which stays the same wherever the
#: file is, so the copy of this package that mutmut mutates is still this package.
_LIBRARY_PACKAGES = frozenset({"process_improve", "sklearn", "mutmut"})

#: The numerical packages that call back into the library: a minimiser's objective, a root finder's
#: function, ``DataFrame.apply``. Their frames between two of the library's are the library's own
#: work, and a warning that named one of their lines would be dropped by the tool layer, which leaves
#: out most of what these packages raise (:func:`is_numerical_noise`).
_CALLBACK_PACKAGES = frozenset({"numpy", "scipy", "pandas", "statsmodels", "patsy"})

#: The packages whose own warnings are mostly noise to a caller of a tool or a reader of the app,
#: such as a saturated fit's division by zero: the library says what those mean in its own warnings.
NUMERICAL_PACKAGES = ("numpy", "scipy", "statsmodels", "pandas", "patsy", "sklearn")

#: The warnings of those packages that are not noise: a fit that stopped before it converged, and a
#: matrix solved near singularity. Nothing else in the result says so. They are named, not imported,
#: so that no optional package is loaded to read them; statsmodels and scikit-learn each have a
#: ``ConvergenceWarning``, and the one name covers both.
_NUMERICAL_SIGNALS = frozenset(
    {
        "ConvergenceWarning",
        "IterationLimitWarning",
        "HessianInversionWarning",
        "PerfectSeparationWarning",
        "SingularMatrixWarning",
        "CollinearityWarning",
        "OptimizeWarning",
        "LinAlgWarning",
        "RankWarning",
        "IntegrationWarning",
    }
)


def is_numerical_noise(filename: str, category: type[Warning]) -> bool:
    """Say whether a warning is one a caller of a tool, or a reader of the app, is spared.

    Two kinds are: an ``EncodingWarning``, which Python raises only when a developer asks
    (``PYTHONWARNDEFAULTENCODING``, as the tests run) and which is about code, never about the
    caller's data; and a warning raised inside one of :data:`NUMERICAL_PACKAGES`, unless its class,
    or a class it inherits, says the numbers may be wrong (a fit that did not converge, a matrix
    near singularity).

    Parameters
    ----------
    filename : str
        The file the warning names, as ``warnings.WarningMessage.filename`` gives it.
    category : type[Warning]
        The warning's class.

    Returns
    -------
    bool
        True when the warning is left out.
    """
    if issubclass(category, EncodingWarning):
        return True
    if not _NUMERICAL_SIGNALS.isdisjoint(cls.__name__ for cls in category.__mro__):
        return False
    return _in_a_numerical_package(filename)


def _in_a_numerical_package(filename: str) -> bool:
    """Say whether *filename* lies in the installed directory of one of :data:`NUMERICAL_PACKAGES`.

    The directory is the imported package's own, not any directory of that name: a checkout of
    this library under a folder called ``pandas`` is still this library. A package that is not
    imported has raised nothing. A relative name that starts with the package's name is the
    package's too: Pyodide's wheels hold compiled files only, which carry the name they were
    compiled under (``numpy/_core/fromnumeric.py``), so on factori.al no warning has a full path.
    """
    path = Path(filename)
    if not path.is_absolute():
        return len(path.parts) > 1 and path.parts[0] in NUMERICAL_PACKAGES
    for package in NUMERICAL_PACKAGES:
        origin = getattr(sys.modules.get(package), "__file__", None)
        if origin is not None and path.is_relative_to(Path(origin).parent):
            return True
    return False


def user_stacklevel() -> int:
    """Return the ``stacklevel`` that points a warning at the first frame outside the library: the caller's line.

    Pass it as ``warnings.warn(..., stacklevel=user_stacklevel())``. A fixed count is wrong as
    soon as a frame comes between the caller and the warning: a private helper, sklearn's
    ``_fit_context`` wrapper, a subclass's ``fit``, an inner fit, or mutmut's trampoline. The
    warning then names a line in the library, which the caller cannot act on (#1079).

    Frames of numpy, scipy, pandas, statsmodels or patsy that the library calls, and that call the
    library back, are passed over as well (#1169). Where nothing of the library lies beyond them,
    as when a caller hands a library function to scipy, the warning names the first of them.
    """
    frame = inspect.currentframe()
    frame = frame.f_back if frame is not None else None  # the function that warns: stacklevel 1
    level, callback_start = 1, None
    while frame is not None:
        package = str(frame.f_globals.get("__name__", "")).partition(".")[0]
        if package in _LIBRARY_PACKAGES:
            callback_start = None
        elif package in _CALLBACK_PACKAGES:
            callback_start = callback_start or level
        else:
            break
        frame = frame.f_back
        level += 1
    return callback_start or level
