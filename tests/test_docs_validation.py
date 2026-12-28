"""The record of what was validated (``docs/validation.rst``) says what the catalog and the references hold today.

The page is written by hand. Its counts of the printed numbers are the reference catalog's, so a case that joins the
catalog fails here until the page says so.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import reference_catalogue
from process_improve.experiments.reference_catalogue import reference_sources
from process_improve.monitoring.control_charts import ControlChart
from process_improve.multivariate.methods import PLS, MCUVScaler
from tests.test_multivariate import fixture_pls_model_simca_1_component  # noqa: F401 - a fixture, used by its name
from tests.web._support import catalog_counts

ROOT = Path(__file__).parents[1]
DATASETS = ROOT / "src" / "process_improve" / "datasets"
RECORD = (ROOT / "docs" / "validation.rst").read_text(encoding="utf-8")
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


def compared_numbers() -> Iterator[tuple[dict, dict, list[str]]]:
    """Yield each check of the catalog that compares a number: its printed number, the check and each text compared."""
    for _, _, expected, check in reference_catalogue._each_check():
        if check.get("kind") not in {**reference_catalogue._VALUE_KINDS, **reference_catalogue._FIT_KINDS}:
            continue
        texts = np.ravel(np.asarray(check.get("printed", expected["value"]), dtype=object))
        yield expected, check, [reference_catalogue._ROMAN.get(str(text).strip(), str(text)) for text in texts]


def rules_of_agreement() -> Counter:
    """Count the numbers under each rule of the catalog's checks other than the plain half unit."""
    number, counts = reference_catalogue._number, Counter()
    for expected, check, texts in compared_numbers():
        if check.get("expression"):
            counts["expression"] += 1
            continue
        signs, digits = zip(*map(number, texts), strict=True)
        counts["of_rounded"] += "of_rounded" in check
        counts["data_rounding"] += "data_rounding" in check
        if check.get("decimals") is not None:
            allowed = 0.5 * 10.0 ** -check["decimals"]
            half_units = [reference_catalogue._tolerance(text) for text in digits]
            counts["fewer decimals"] += allowed > 2 * min(half_units)
            counts["more decimals"] += 2 * allowed < max(half_units)
        if any(signs):
            counts["bound"] += 1
            alone = len(reference_catalogue._checks(expected)) == 1
            printed = reference_catalogue._NUMBER.fullmatch(str(expected["value"]))
            counts["number as a bound"] += alone and printed is not None and printed[1] is None
        elif len(digits) == 1:
            counts["whole"] += digits[0].lstrip("+-").isdigit()
    return counts


def test_the_page_states_every_rule_by_which_a_number_agrees_with_its_count():
    """The plain rule is half a unit of the last printed digit; the page lists the numbers under another one."""
    counts = rules_of_agreement()
    lines = [
        f"- {counts['bound']:,} are bounds, such as p < 0.05.",
        f"{counts['number as a bound']:,} of these stand for a number the source prints",
        f"- {counts['of_rounded']:,} are worked by the source from numbers it has already rounded",
        f"- {counts['data_rounding']:,} come from a fit to data that the source prints rounded.",
        f"- {counts['fewer decimals']:,} are held to one digit fewer than the source prints",
        f"- {counts['whole']:,} are whole numbers,",
        f"- {counts['more decimals']:,} are held to more decimals than the source prints",
        f"- {counts['expression']:,} are sums that the source writes out",
    ]
    missing = [line for line in lines if line not in TEXT]
    assert not missing, "write in docs/validation.rst:\n" + "\n".join(missing)
    assert len(counts) == len(lines), "a rule that joins the count joins the page"


def test_the_individuals_chart_differs_from_the_reference_r_package_as_the_page_says():
    """The reference's own values, printed by R: center 238.78, standard deviation 10.43234."""
    y = pd.read_csv(DATASETS / "monitoring" / "rubber-colour.csv")["Colour"].to_numpy()
    chart = ControlChart(variant="xbar.no.subgroup", style="regular")
    chart.calculate_limits(y)
    from_moving_range = np.abs(np.diff(y)).mean() / 1.128
    assert from_moving_range == pytest.approx(10.43234, abs=5e-6)
    ours, theirs = (
        f"{chart.target - 3 * sigma:.2f} to {chart.target + 3 * sigma:.2f}" for sigma in (chart.s, from_moving_range)
    )
    assert (
        f"On the {len(y)} values of the test the two are {chart.s:.2f} and {from_moving_range:.2f}, so the limits at "
        f"three standard deviations are {ours} here and {theirs} there. The center line is {chart.target:.2f} in both."
    ) in TEXT


def test_the_pls_of_the_ldpe_data_is_as_near_the_reference_as_the_page_says():
    """Element by element, each component turned to the reference's sign."""
    folder = DATASETS / "multivariate" / "LDPE"
    values = pd.read_csv(folder / "LDPE.csv", index_col=0).to_numpy()
    model = PLS(n_components=6).fit(*(MCUVScaler().fit_transform(block) for block in (values[:, :14], values[:, 14:])))
    expected = {name: pd.read_csv(folder / f"{name}.csv", header=None).to_numpy() for name in "TPWCU"}
    fitted = {
        "T": model.scores_,
        "P": model.x_loadings_,
        "W": model.x_weights_,
        "C": model.y_loadings_,
        "U": model.y_scores_,
    }
    turn = np.sign(np.sum(fitted["T"].to_numpy() * expected["T"], axis=0))
    for name, frame in fitted.items():
        np.testing.assert_allclose(frame.to_numpy() * turn, expected[name], rtol=0, atol=3e-4, err_msg=name)
    for a in (3, 6):
        t2 = pd.read_csv(folder / f"Hotellings_T2_A{a}.csv", header=None).to_numpy().ravel()
        np.testing.assert_allclose(model.hotellings_t2_.iloc[:, a - 1], t2, rtol=0, atol=1e-3)
    assert "each score, loading and weight to 0.0003, and T2 of each row to 0.001." in TEXT

    # The reference prints 15.2017 for the 95% limit of T2; the package's is (N + 1) / N times it.
    ratio = model.hotellings_t2_limit(0.95, judged_rows="new") / 15.2017
    assert ratio == pytest.approx(55 / 54, abs=1e-5)
    assert f"{ratio - 1:.1%} more on the 54 rows of the LDPE data" in TEXT


def test_the_distance_to_the_model_agrees_once_weighted_by_the_modeling_power(fixture_pls_model_simca_1_component):  # noqa: F811
    """The values recorded for 11 rows weight each residual by ``1 - sd(residuals) / sd(variable)``, at least 0.

    The two standard deviations have ``N - A - 1`` and ``N - 1`` degrees of freedom.
    """
    data = fixture_pls_model_simca_1_component
    x, y = (MCUVScaler().fit_transform(np.asarray(data[key], dtype=float)).to_numpy() for key in ("X", "y"))
    model = PLS(n_components=1).fit(x, y)
    residuals = x - model.scores_.to_numpy() @ model.x_loadings_.to_numpy().T
    n = len(x)
    power = 1 - np.sqrt(np.sum(residuals**2, axis=0) / (n - 2)) / x.std(axis=0, ddof=1)

    def relative(distance: np.ndarray) -> np.ndarray:
        return distance / np.sqrt(np.mean(distance**2))

    weighted = relative(np.linalg.norm(residuals * power.clip(min=0), axis=1))
    np.testing.assert_allclose(weighted, data["DModX"], rtol=0, atol=1e-4)
    as_it_is = relative(model.spe_.to_numpy().ravel())
    assert np.abs(as_it_is - data["DModX"]).max() > 0.5, "without the weight the two differ, as the page says"
    assert f"the {n} values agree to 0.0001" in TEXT
