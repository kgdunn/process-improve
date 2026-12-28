"""The record of what was validated (``docs/validation.rst``) says what the catalog and the references hold today.

The page is written by hand. Its counts of the printed numbers are the reference catalog's, so a case that joins the
catalog fails here until the page says so.
"""

from __future__ import annotations

import re
from pathlib import Path

from process_improve.experiments.reference_catalogue import reference_sources
from tests.web._support import catalog_counts

RECORD = (Path(__file__).parents[1] / "docs" / "validation.rst").read_text(encoding="utf-8")
#: The page's words, each run of white space as one space.
TEXT = " ".join(RECORD.split())


def rows_of(section: str) -> dict[str, list[str]]:
    """Return the rows of a section's list tables, each by its first cell, up to the next section's label."""
    text = RECORD.split(f".. _{section}:")[1].split("\n.. _")[0]
    rows = re.findall(r"^   \* - (.*?)(?=^   \* - |^\S|\Z)", text, flags=re.DOTALL | re.MULTILINE)
    cells = [[" ".join(cell.split()) for cell in re.split(r"\n     -(?: |$)", row, flags=re.MULTILINE)] for row in rows]
    return {first: rest for first, *rest in cells}


def test_the_counts_of_the_printed_numbers_are_the_catalog_s():
    total = catalog_counts()["totals"]
    recomputed = f"{total['checked'] / total['printed']:.1%}"
    left_out = f"{total['unchecked'] / total['printed']:.1%}"
    same = f"{total['same'] / total['checked']:.1%} of those recomputed"
    differ = f"{total['differ'] / total['checked']:.1%} of those recomputed"
    rows = rows_of("validation-sources")
    assert rows["In the catalog"][0] == f"{total['printed']:,}"
    assert rows["Recomputed by the library"] == [f"{total['checked']:,}", recomputed]
    assert rows["Recomputed, and the same as the source prints"] == [f"{total['same']:,}", same]
    assert rows["Recomputed, and different for a recorded cause"] == [f"{total['differ']:,}", differ]
    assert rows["Not recomputed, for a recorded cause"] == [f"{total['unchecked']:,}", left_out]
    sources = len(reference_sources())
    assert f"- {sources} books, handbooks and papers" in TEXT
    assert f"experiments of {sources} sources" in TEXT


def test_every_cause_of_a_number_that_differs_or_is_not_recomputed_has_its_count():
    counts = catalog_counts()
    rows = rows_of("validation-sources")
    said = {cause.strip("`"): int(rest[0].replace(",", "")) for cause, rest in rows.items() if cause.startswith("``")}
    assert said == counts["differs"]
    unchecked = counts["unchecked"]
    assert (
        f"Of the {counts['totals']['unchecked']:,} numbers that are not recomputed, {unchecked['not_a_result']:,} have "
        "nothing to recompute (a page number, a count the source states), "
        f"{unchecked['library_gap']:,} need a function the library does not have yet, "
        f"{unchecked['data_not_printed']:,} depend on data the source does not print, and {unchecked['check_gap']:,} "
        "are computed but not yet read by a check."
    ) in TEXT
    assert len(unchecked) == 4, "a cause that joins the catalog joins the sentence"


def test_what_the_comparisons_found_repeats_the_same_counts():
    counts = catalog_counts()
    differs, unchecked = counts["differs"], counts["unchecked"]
    assert f"- {differs['source_error']:,} printed numbers that a source misprints or works out wrongly" in TEXT
    assert (
        f"- {unchecked['library_gap']:,} printed numbers that need a function the library does not have yet, "
        f"{differs['unexplained']:,} that differ for a cause not known yet, and {differs['library']:,} that differs "
        "for a bug or limit of the library."
    ) in TEXT
