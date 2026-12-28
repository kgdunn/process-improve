"""(c) Kevin Dunn, 2010-2026. MIT License.

The version of the installed package, from the metadata of its distribution.

``process_improve.__version__`` is read from here when it is first asked for: reading the metadata
imports ``importlib.metadata``, which ``import process_improve`` has no need of.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version


def _installed() -> str:
    """Return the installed version, or ``"(unreleased)"`` for a source tree that was never installed."""
    try:
        return version("process-improve")
    except PackageNotFoundError:
        return "(unreleased)"


__version__ = _installed()
