"""What the library warns of when it fits the reference catalog's data, and the analyses that a fit cannot do.

The catalog's engine silences the warnings of a fit and, when an analysis is refused, fits again with a shorter list
of analyses (``reference_catalogue._Fits``). So a warning a user gets on a case's data, and an analysis that stops
working on it, would pass unseen. Here every fit of the catalog is made again with its warnings recorded, and held to
``reference_catalogue_warnings.txt``: one line for each case that warns or falls back, with its source, the analyses a
fit ended on when not the full list, and each warning's class and first words, its numbers written ``#``.

Two warnings of other packages are left out, as they come and go with their versions and the processor: NumPy's of its
arithmetic ("divide by zero encountered in ..."), which a fit with no residual degrees of freedom sets off or not by
the last digit of a residual, and statsmodels' ``SingularMatrixWarning``, new in its version 0.15.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import pytest

from process_improve.experiments import reference_catalogue

RECORD = Path(__file__).with_name("reference_catalogue_warnings.txt")
FULL = ", ".join(reference_catalogue._ANALYSES)
NUMBER = re.compile(r"\d+(?:\.\d+)?(?:e[-+]?\d+)?")


def _said(warning: warnings.WarningMessage) -> str | None:
    """Return a warning as the record has it, or ``None`` for one that depends on the versions and the processor."""
    words, name = " ".join(str(warning.message).split()), warning.category.__name__
    if name == "SingularMatrixWarning" or " encountered in " in words:
        return None
    return f"{name}: {NUMBER.sub('#', words)[:60].rstrip(' .')}"


def _fitted(check: dict) -> list[dict]:
    """Return what the engine fits for a check: the check, each response's goal of a desirability, or nothing."""
    kind = check.get("kind")
    of_fit = kind == "active_effects" or kind in reference_catalogue._FIT_KINDS
    return check.get("goals", [check] if of_fit else [])


def _lines(source: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fit every case of a source as the engine does, and return the line of each that warns or falls back."""
    analyze, said, ended = reference_catalogue.analyze_experiment, set(), []

    def recorded(*args: object, analysis_type: list[str], **options: object) -> dict:
        with warnings.catch_warnings(record=True) as given:
            warnings.simplefilter("always")
            try:
                found = analyze(*args, analysis_type=analysis_type, **options)
                ended[-1] = ", ".join(analysis_type)
            finally:
                said.update(filter(None, map(_said, given)))
        return found

    monkeypatch.setattr(reference_catalogue, "analyze_experiment", recorded)
    fits, notes = reference_catalogue._Fits(), {}
    for _, entry, _, check in reference_catalogue._each_check(source):
        said.clear()
        for fitted in _fitted(check):
            ended.append(FULL if fitted.get("model") is None else "none")
            before = len(fits._done)
            fits(entry, fitted)
            if len(fits._done) > before and ended[-1] != FULL:
                said.add(f"ended on: {ended[-1]}")
        notes.setdefault(entry["name"], set()).update(said)
    return sorted(" | ".join([source, name, *sorted(note)]) for name, note in notes.items() if note)


@pytest.mark.slow
@pytest.mark.parametrize("source", sorted(reference_catalogue.reference_sources()))
def test_each_case_warns_and_falls_back_as_recorded(source, monkeypatch):
    recorded = {line for line in RECORD.read_text(encoding="utf-8").splitlines() if line.startswith(f"{source} | ")}
    found = set(_lines(source, monkeypatch))
    add, remove = ("\n".join(sorted(lines)) for lines in (found - recorded, recorded - found))
    assert found == recorded, f"{RECORD.name} no longer holds.\nLines to add:\n{add}\nLines to remove:\n{remove}"


def test_the_record_is_sorted_and_names_sources_of_the_catalog():
    lines = RECORD.read_text(encoding="utf-8").splitlines()
    assert lines == sorted(set(lines))
    assert {line.split(" | ")[0] for line in lines} <= reference_catalogue.reference_sources().keys()
