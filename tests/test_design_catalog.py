"""The design catalog: published and generated designs, each described by the facets a reader filters on."""

from __future__ import annotations

import dataclasses
import itertools
import re
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from process_improve.experiments import compare_designs, design_catalog, generate_design
from process_improve.experiments._orthogonal_arrays import ORTHOGONAL_ARRAY_NAMES, orthogonal_array
from process_improve.experiments.compare import MEASURES
from process_improve.experiments.design_catalog import (
    CATALOG_URL,
    FAMILIES,
    GENERATED,
    GLYPH_ROWS,
    INDEX_FIELDS,
    CatalogQuery,
    catalog_comparisons,
    catalog_errata,
    catalog_families,
    catalog_feed,
    catalog_records,
    catalog_sources,
    catalog_topics,
    design_facets,
    glyph,
    normalize_family,
    printed_checks,
    published_runs,
    search_catalog,
)
from process_improve.experiments.design_measures import estimable_models
from process_improve.experiments.factor import Factor
from process_improve.experiments.reference_catalogue import (
    reference_designs,
    reference_experiments,
    reference_sources,
    reference_topics,
    reproduce_reference_catalog,
)


@pytest.fixture(scope="module")
def records() -> list[dict]:
    """Build the whole catalog once: every published entry and every generated design."""
    return catalog_records()


# --------------------------------------------------------------------------- families
@pytest.mark.parametrize(
    ("text", "family"),
    [
        ("2^(5-2) fractional factorial", "fractional_factorial"),
        ("2^(7-4) fraction and its fold-over", "fractional_factorial"),
        ("2^3 full factorial in two blocks", "full_factorial"),
        ("3^2 factorial", "full_factorial"),
        ("2^2 factorial with a centre point (EVOP)", "full_factorial"),
        ("CCD", "ccd"),
        ("rotatable central composite design", "ccd"),
        ("CCF, k = 3, 6 centre runs", "ccd"),
        ("small composite: 2^(4-1) resolution III cube, 8 star points, 4 centre runs", "ccd"),
        ("Box-Behnken, k = 3, 3 centre runs", "box_behnken"),
        ("DSD-augmented definitive screening design (DSD-augment method)", "dsd"),
        ("mixed-level OMARS design, foldover", "omars"),
        ("Taguchi L18", "orthogonal_array"),
        ("Plackett-Burman", "plackett_burman"),
        ("4-by-4 Graeco-Latin Square", "latin_square"),
        ("randomized complete block design", "block_design"),
        ("D-optimal, chosen from the 20 candidates of Table 5.1", "optimal"),
        ("optimal design, two categorical factors", "optimal"),
        ("minimum-run resolution IV design", "optimal"),
        ("two-level resolution V design, irregular", "fractional_factorial"),
        ("conference matrix", "dsd"),
        ("{3, 2} simplex lattice, pure blends twice and binary blends three times", "mixture"),
        ("strip plot: implant 2^3 crossed with anneal 2^3, three sizes of experimental unit", "split_plot"),
        ("two-group comparison", "comparison"),
        ("regression on one variable", "comparison"),
        ("single-factor random effects design", "comparison"),
        ("steps along a path of steepest ascent", "comparison"),
        ("one factor at five equally spaced levels", "comparison"),
        ("extreme vertices design, four components", "mixture"),
        ("component-amount design in two orthogonal blocks", "mixture"),
        ("exact approximation to a measure design", "optimal"),
        ("symmetric designs for a straight line (m3 = 0)", "comparison"),
        ("confirmatory runs", "comparison"),
        ("observational data", "comparison"),
        ("five factors in 16 runs", "fractional_factorial"),
        ("designs for main effects and two-factor interactions", "fractional_factorial"),
        ("other", "other"),
        # A word that is a rule by itself files what only shares the word (#1478). "crossed": a classification.
        ("two-way crossed with replication", "comparison"),
        ("nested and crossed", "comparison"),
        ("crossed arrays: inner 2^3 full factorial x outer 2^2 full factorial", "orthogonal_array"),
        ("crossed inner and outer arrays", "orthogonal_array"),
        ("D-optimal design with an outer array", "orthogonal_array"),
        # "simplex": a regular simplex is a first-order design in independent factors, not a blend.
        ("regular simplex", "other"),
        ("simplex", "other"),
        ("simplex-sum composite design", "ccd"),
        ("axial simplex", "mixture"),
        ("simplex centroid, q = 4", "mixture"),
        ("mixture simplex-lattice", "mixture"),
        ("augmented simplex lattice", "mixture"),
        # One kind of record, one family: a fitted equation printed without its runs, of any degree.
        ("fitted second-degree equations", "comparison"),
        ("fitted second-order equation", "comparison"),
        ("first-order fitted equation (runs not printed here)", "comparison"),
        ("irregular second-order design", "other"),
        ("supersaturated design from a Hadamard matrix", "supersaturated"),
        ("Plackett-Burman design in 12 runs, sorted by its last column", "plackett_burman"),
        # pid-book records that were typed "other" (#1483).
        ("3^3 full factorial", "full_factorial"),
        ("mixture with lower bounds, in pseudocomponents", "mixture"),
        ("mixture crossed with process variables", "mixture"),
        ("runs along the path of steepest ascent", "comparison"),
        ("one factor at a time (COST)", "comparison"),
        ("point exchange over a candidate set: the starting design", "optimal"),
        ("fold-over: a half design, its mirror image and a center run", "fractional_factorial"),
        ("2^(4-1) fractional factorial (D = ABC in every printed row)", "fractional_factorial"),
        ("2^2 factorial with one corner replaced by two runs inside a constraint", "full_factorial"),
        ("split-plot case study augmented with a four-run resolution III fraction", "split_plot"),
    ],
)
def test_a_design_type_in_words_names_its_family(text, family):
    assert normalize_family(text) == family


@pytest.mark.slow
@pytest.mark.dataset
def test_every_published_entry_has_a_family_and_few_have_none(records):
    published = [r for r in records if r["collection"] == "published"]
    entries = [*reference_experiments(), *reference_designs()]
    assert len(published) == sum(len(design_catalog._arrangements(e)) for e in entries), "each blocking a record"
    assert {r["family"] for r in records} <= set(FAMILIES)
    unknown = [r["design_text"] for r in published if r["family"] == "other"]
    # pid-book's 7 "other", designs that work a calculation (#1483), two projections, and four designs of Montgomery's
    # that no family holds: an equiradial hexagon, a hybrid design, a sphere-packing design and a simplex design of
    # first order. Box and Draper's 42: 13 entries that print no design (an exercise in algebra, a table of values, a
    # response function that is not fitted), five Koshal designs, and 24 response surface designs no family holds (a
    # hexagon, a dodecahedron, an all-bias design, regular simplex, third-order and three-level designs). McMullen and
    # Jurica's 1: runs chosen round by round by SNOBFIT, an optimizer, not by a design
    assert len(unknown) <= 56, f"a rule is needed for: {sorted(set(unknown))}"


#: The orthogonal arrays whose runs are not an array of strength 2, each with its cause. They are Taguchi's
#: layouts and techniques, so the family holds them; its card describes the plain array.
NOT_A_PLAIN_ARRAY = {
    "schmidt-pwa-solderability-l18": "a dummy level: a two-level factor in a three-level column of the L18",
    "schmidt-gold-wire-bonding-l8": "as run: three runs of the L8 were made at another speed than the array's",
    "schmidt-operating-system-d-optimal": "a D-optimal inner array under a noise array, not an orthogonal one",
    "ullmann-robust-inner-outer": "an inner array with three center runs added",
    "montgomery-connector-outer-array": "as printed: the source misprints one setting, a source_error of its check",
}


def _pairwise_balanced(runs: np.ndarray) -> bool:
    """Say whether each combination of the levels of any two columns appears equally often: strength 2."""
    for a in range(runs.shape[1]):
        for b in range(a + 1, runs.shape[1]):
            _, counts = np.unique(runs[:, [a, b]], axis=0, return_counts=True)
            combinations = len(np.unique(runs[:, a])) * len(np.unique(runs[:, b]))
            if len(counts) != combinations or counts.min() != counts.max():
                return False
    return True


@pytest.mark.slow
@pytest.mark.dataset
def test_a_family_s_records_are_what_its_card_says(records):
    """A card's defining sentence is held against the family's own records (#1478).

    An orthogonal array's card says that each combination of the levels of any two factors appears equally
    often, and a supersaturated design's that it has no more runs than factors. A record a rule files wrongly,
    or stores at another size, fails here unless its cause is written down. A record that is in the wrong
    family and still satisfies the sentence passes: ``test_a_design_type_in_words_names_its_family`` holds
    the rules themselves.
    """
    arrays = [r for r in records if r["family"] == "orthogonal_array" and r["coded_runs"]]
    assert len(arrays) > 50
    not_plain = {r["id"] for r in arrays if not _pairwise_balanced(np.asarray(r["coded_runs"], dtype=float))}
    assert not_plain == set(NOT_A_PLAIN_ARRAY), "a new one needs its cause, and one that is fixed leaves the list"
    supersaturated = [r for r in records if r["family"] == "supersaturated"]
    assert len(supersaturated) >= 5
    for record in supersaturated:
        if record["kind"] != "facts":  # a table of designs' sizes, such as Jones et al.'s (2020), has no one size
            assert record["n_runs"] <= record["n_factors"], record["id"]


def test_every_family_with_a_year_names_the_work_that_published_it():
    families = catalog_families()
    assert set(families) == set(FAMILIES)
    for key, family in families.items():
        assert family["label"], key
        assert (family["year"] is None) == (family["reference"] == ""), key
        if family["year"] is not None:
            assert f"({family['year']})" in family["reference"], key
    # A group of the catalog has no one first work. Every family of designs has one (#1479): the Latin square,
    # the randomized blocks and the split plot are in Fisher's book of 1925, each in a section of its own.
    assert {key for key, family in families.items() if family["year"] is None} == {"comparison", "other"}
    for key, section in (("block_design", 48), ("latin_square", 49), ("split_plot", 42)):
        assert families[key]["year"] == 1925, key
        assert f"Statistical Methods for Research Workers, section {section}" in families[key]["reference"], key


# --------------------------------------------------------------------------- what a design estimates
def _coded(design_type: str, k: int, **options) -> np.ndarray:
    factors = [Factor(name=chr(ord("A") + i), low=-1, high=1) for i in range(k)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a DSD leaves no error degrees of freedom: not what these tests are about
        result = generate_design(factors, design_type=design_type, **options)
    return result.design[[f.name for f in factors]].to_numpy(dtype=float)


def test_a_resolution_three_fraction_estimates_main_effects_only():
    coded = _coded("fractional_factorial", 7, resolution=3, n_center_points=0)
    assert len(coded) == 8
    assert estimable_models(coded, ["numeric"] * 7) == {
        "main_effects": True,
        "interactions": False,
        "quadratic": False,
    }


def test_a_central_composite_design_estimates_the_full_quadratic():
    coded = _coded("ccd", 3, alpha="face_centered", n_center_points=3)
    assert estimable_models(coded, ["numeric"] * 3)["quadratic"] is True


def test_a_factor_held_at_one_level_adds_nothing_to_estimate():
    runs = np.array([[-1.0, 1.0], [1.0, 1.0], [-1.0, 1.0], [1.0, 1.0]])
    assert estimable_models(runs, ["numeric", "categorical"])["main_effects"] is True


def test_the_glyph_spells_each_setting_as_a_letter():
    assert glyph(np.array([[-2.0, -1.0, 0.0], [1.0, 2.0, np.nan]])) == "afkpu."


def test_a_large_design_is_drawn_from_evenly_spaced_runs():
    coded = _coded("full_factorial", 8, n_center_points=0)
    assert len(coded) == 256
    picture = glyph(coded)
    assert len(picture) == GLYPH_ROWS * 8
    assert set(picture) == {"f", "p"}


def test_the_facets_of_a_definitive_screening_design():
    coded = _coded("dsd", 6)
    facets = design_facets(coded, ["numeric"] * 6)
    assert facets["n_runs"] == 13
    assert facets["n_centre"] == 1
    assert facets["levels"] == [3] * 6
    assert facets["models"]["main_effects"] is True
    assert facets["runs_per_parameter"] == round(13 / 7, 2)
    assert len(facets["glyph"]) == 13 * 6


def _coefficients(levels: list[int], kinds: list[str], model: str) -> int:
    """Count a model's coefficients from the factors' levels: the intercept, and L - 1 for a categorical factor."""
    main = [count - 1 if kind == "categorical" else 1 for count, kind in zip(levels, kinds, strict=True)]
    total = 1 + sum(main)
    if model in {"interactions", "quadratic"}:
        total += sum(a * b for a, b in itertools.combinations(main, 2))
    return total + (kinds.count("numeric") if model == "quadratic" else 0)


@pytest.mark.parametrize(
    ("levels", "kinds", "coefficients"),
    [
        ([3, 3], ["categorical", "categorical"], 9),  # 1 + 2 + 2 + 4: saturated; 2.25 was stated
        ([2, 4], ["categorical", "categorical"], 8),  # 1 + 1 + 3 + 3: saturated; 2.0 was stated
        ([3, 2, 2], ["categorical", "numeric", "numeric"], 10),  # 1 + 2 + 1 + 1 + 2 + 2 + 1
        ([3, 3], ["categorical", "numeric"], 7),  # 1 + 2 + 1 + 2 + 1, with the numeric factor's square
        ([6], ["categorical"], 6),
        ([2, 2, 2], ["numeric", "numeric", "numeric"], 7),
    ],
)
def test_the_runs_per_parameter_count_every_level_of_a_categorical_factor(levels, kinds, coefficients):
    """EX3-02: a full factorial, twice over, against the coefficients counted by hand."""
    runs = np.array(list(itertools.product(*(np.linspace(-1, 1, count) for count in levels))))
    assert design_facets(runs, kinds)["runs_per_parameter"] == round(len(runs) / coefficients, 2)
    assert design_facets(np.vstack([runs, runs]), kinds)["runs_per_parameter"] == round(2 * len(runs) / coefficients, 2)


@pytest.mark.slow
def test_every_record_s_runs_per_parameter_are_over_its_model_s_coefficients(records):
    """EX3-02: 168 records counted too few coefficients for a categorical factor, and 5 too many."""
    wrong, counted = [], 0
    for record in records:
        model = next((m for m in ("quadratic", "interactions", "main_effects") if record["models"].get(m)), None)
        if model is None or record["runs_per_parameter"] is None:
            assert record["runs_per_parameter"] is None, record["id"]
            continue
        kinds = [factor.get("type") or "numeric" for factor in record["factors"]]
        counted += 1
        if record["runs_per_parameter"] != round(record["n_runs"] / _coefficients(record["levels"], kinds, model), 2):
            wrong.append(record["id"])
    assert wrong == []
    assert counted > 1000
    stated = {r["id"]: r["runs_per_parameter"] for r in records}
    assert stated["montgomery-gauge-rr-random-factors"] == 2.0, "120 runs, 20 parts by 3 operators: 30.0 was stated"
    assert stated["anderson-whitcomb-dice-colours"] == 14.0, "56 runs, four colors: 28.0 was stated"
    assert stated["montgomery-problem-5-13"] == 3.6, "18 runs, a two-level category has no square: 3.0 was stated"


# --------------------------------------------------------------------------- published entries
def test_printed_settings_are_coded_from_the_factor_s_range():
    entry = {
        "factors": [
            {"name": "T", "low": 160, "high": 180, "type": "numeric"},
            {"name": "K", "low": "A", "high": "B", "type": "categorical"},
        ],
        "runs": {"columns": ["No.", "T", "K", "y"], "rows": [[1, 160, "A", 60], [2, 170, "B", 72], [3, None, "Z", 1]]},
    }
    coded = published_runs(entry)
    assert coded is not None
    np.testing.assert_array_equal(coded[:2], [[-1.0, -1.0], [0.0, 1.0]])
    assert np.isnan(coded[2]).all(), "a blank and an unknown label are no settings"


def test_a_level_printed_as_a_number_is_coded_as_the_level_listed_as_text():
    """Davies's lots, listed as "1" to "3" and printed as 1 to 3: each is coded at its place among the levels."""
    lots = {"name": "Lot", "type": "categorical", "levels": ["1", "2", "3"]}
    entry = {"factors": [lots], "runs": {"columns": ["Lot", "y"], "rows": [[1, 5.0], [2.0, 6.0], ["3", 7.0]]}}
    np.testing.assert_array_equal(published_runs(entry), [[-1.0], [0.0], [1.0]])


def test_two_levels_listed_high_first_are_coded_low_first_as_the_source_codes_them():
    """Montgomery's mortars, listed modified then unmodified, with unmodified the low: it is coded -1."""
    mortar = {"name": "mortar", "type": "categorical", "levels": ["modified", "unmodified"]}
    mortar |= {"low": "unmodified", "high": "modified"}
    entry = {
        "factors": [mortar],
        "runs": {"columns": ["mortar", "y"], "rows": [["unmodified", 16.9], ["modified", 16.6]]},
    }
    np.testing.assert_array_equal(published_runs(entry), [[-1.0], [1.0]])


def test_a_table_of_coded_runs_that_prints_a_categorical_factor_s_levels_codes_them():
    """Goos and Jones's suppliers 1, 2 and 3 beside coded settings: the suppliers are levels, the settings codes."""
    factors = [
        {"name": "x", "low": 0, "high": 10, "type": "numeric"},
        {"name": "supplier", "type": "categorical", "levels": [1, 2, 3], "low": 1, "high": 3},
    ]
    rows = [[-1, 1, 5.0], [1, 2, 6.0], [0, 3, 7.0]]
    entry = {"factors": factors, "runs": {"columns": ["x", "supplier", "y"], "rows": rows, "coded": True}}
    np.testing.assert_array_equal(published_runs(entry), [[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    codes = {**entry, "runs": {**entry["runs"], "rows": [[-1, -1, 5.0], [1, 0, 6.0], [0, 1, 7.0]]}}
    np.testing.assert_array_equal(published_runs(codes), [[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]], "codes stay codes")


_SOURCE = {"key": "a-source", "year": 2000}


def test_a_block_column_is_each_run_s_block_and_no_factor_of_the_design():
    """A 3^2 in three blocks that lists its block as a factor: the record keeps the block apart, run by run."""
    entry = {
        "name": "three-blocks",
        "design": {"type": "3^2 factorial in three blocks"},
        "factors": [
            {"name": "A", "low": 0, "high": 2, "type": "numeric"},
            {"name": "block", "type": "categorical", "levels": ["1", "2", "3"]},
        ],
        "runs": {"columns": ["A", "block", "y"], "rows": [[0, 1, 5.0], [1, 2, 6.0], [2, 3, 7.0], [0, 2, 4.0]]},
    }
    record = design_catalog._published_record(entry, _SOURCE)
    assert [f["name"] for f in record["factors"]] == ["A"]
    assert record["coded_runs"] == [[-1.0], [0.0], [1.0], [-1.0]]
    assert (record["blocked"], record["blocks"], record["n_blocks"]) == (True, [1, 2, 3, 2], 3)


def test_an_entry_names_its_block_column_when_its_source_calls_the_blocks_something_else():
    """Four pressures in each of three batches: the entry says the batch is the block, and the record keeps it apart."""
    pressure = {"name": "pressure", "type": "categorical", "levels": ["8500", "8700"]}
    batch = {"name": "batch", "type": "categorical", "levels": ["1", "2", "3"]}
    rows = [[p, b, 90.0 + b] for b in (1, 2, 3) for p in ("8500", "8700")]
    entry = {
        "name": "grafts",
        "design": {"type": "randomized complete block design", "blocks": "batch"},
        "factors": [pressure, batch],
        "runs": {"columns": ["pressure", "batch", "y"], "rows": rows},
    }
    record = design_catalog._published_record(entry, _SOURCE)
    assert [f["name"] for f in record["factors"]] == ["pressure"]
    assert (record["blocks"], record["n_blocks"]) == ([1, 1, 2, 2, 3, 3], 3)
    unnamed = design_catalog._published_record(
        {**entry, "design": {"type": "randomized complete block design"}}, _SOURCE
    )
    assert ([f["name"] for f in unnamed["factors"]], unnamed["blocks"]) == (["pressure", "batch"], None)
    assert unnamed["blocked"], "the text still says the design is run in blocks"


@pytest.mark.dataset
def test_every_block_column_an_entry_names_is_in_its_run_table_and_no_factor_of_its_record():
    entries = [*reference_experiments(), *reference_designs()]
    named = [e for e in entries if e["design"].get("blocks") or e["design"].get("blockings")]
    assert len(named) >= 35
    sources = reference_sources()
    for entry in named:
        for arranged in design_catalog._arrangements(entry):
            blocks = arranged["design"]["blocks"]
            columns = [blocks] if isinstance(blocks, str) else blocks
            assert set(columns) <= set(entry["runs"]["columns"]), arranged["name"]
            record = design_catalog._published_record(arranged, sources[entry["source"]])
            assert not set(columns) & {f["name"] for f in record["factors"]}, arranged["name"]
            assert len(record["blocks"]) == len(entry["runs"]["rows"]), arranged["name"]


def test_a_block_of_several_columns_is_each_combination_of_their_values():
    """Two replicates of two shifts each: a block is a shift of a replicate, and neither column is a factor."""
    entry = {
        "name": "shifts",
        "design": {"type": "2^1 in two replicates of two blocks", "blocks": ["rep", "shift"]},
        "factors": [
            {"name": "A", "low": -1, "high": 1, "type": "numeric"},
            {"name": "rep", "type": "categorical", "levels": ["I", "II"]},
        ],
        "runs": {
            "columns": ["rep", "shift", "A", "y"],
            "rows": [["I", 1, -1, 1.0], ["I", 2, 1, 2.0], ["II", 1, -1, 3.0], ["II", 2, 1, 4.0]],
        },
    }
    record = design_catalog._published_record(entry, _SOURCE)
    assert [f["name"] for f in record["factors"]] == ["A"]
    assert (record["blocks"], record["n_blocks"]) == (["I / 1", "I / 2", "II / 1", "II / 2"], 4)


def test_a_whole_plot_is_each_run_s_combination_of_the_columns_the_entry_names():
    """A method within a replicate: each batch of pulp is a whole plot, and the method stays a factor."""
    rows = [[r, m, t, 30.0] for r in ("1", "2") for m in ("1", "2") for t in ("200", "225")]
    entry = {
        "name": "pulp",
        "design": {"type": "split-plot design", "blocks": "replicate", "whole_plots": ["replicate", "method"]},
        "factors": [
            {"name": "replicate", "type": "categorical", "levels": ["1", "2"]},
            {"name": "method", "type": "categorical", "levels": ["1", "2"]},
            {"name": "temperature", "type": "categorical", "levels": ["200", "225"]},
        ],
        "runs": {"columns": ["replicate", "method", "temperature", "strength"], "rows": rows},
    }
    record = design_catalog._published_record(entry, _SOURCE)
    assert [f["name"] for f in record["factors"]] == ["method", "temperature"]
    assert record["whole_plots"] == ["1 / 1", "1 / 1", "1 / 2", "1 / 2", "2 / 1", "2 / 1", "2 / 2", "2 / 2"]
    assert record["split_plot"]


def test_a_column_called_whole_plot_is_each_run_s_whole_plot_unless_the_entry_names_none():
    rows = [[1, -1, -1], [1, -1, 1], [2, 1, -1], [2, 1, 1]]
    entry = {
        "name": "etch",
        "design": {"type": "2^2 factorial"},
        "factors": [{"name": n, "low": -1, "high": 1, "type": "numeric"} for n in ("A", "D")],
        "runs": {"columns": ["whole_plot", "A", "D"], "rows": rows},
    }
    record = design_catalog._published_record(entry, _SOURCE)
    assert (record["whole_plots"], record["split_plot"]) == ([1, 1, 2, 2], True), "named for what it is"
    assert design_catalog._whole_plots({**entry, "design": {"whole_plots": []}}) is None
    assert design_catalog._whole_plots({**entry, "design": {"whole_plots": "plot"}}) is None, "no such column"


@pytest.mark.parametrize(
    ("text", "split"),
    [
        ("both halves: the eight runs of the 2^3, split by the sign of ABC", False),
        ("the 2^3 split by x1x2x3 into two blocks", False),
        ("a split-plot design", True),
        ("split-split-plot design", True),
        ("two-way split plot (strip-plot) design", True),
        ("8 whole plots of 2 subplots", True),
    ],
)
def test_a_design_is_split_plot_when_its_text_names_the_plots_not_where_it_says_split(text, split):
    """Montgomery's two halves of a 2^3 were refused as split-plot designs for the word "split" alone."""
    entry = {"name": "halves", "design": {"type": "2^3 factorial", "details": text}, "factors": []}
    assert design_catalog._published_record(entry, _SOURCE)["split_plot"] is split


@pytest.mark.dataset
def test_every_whole_plot_column_an_entry_names_is_in_its_run_table():
    entries = [e for e in (*reference_experiments(), *reference_designs()) if "whole_plots" in e["design"]]
    assert len(entries) >= 9
    for entry in entries:
        plots = entry["design"]["whole_plots"]
        assert set([plots] if isinstance(plots, str) else plots) <= set(entry["runs"]["columns"]), entry["name"]
        assert len(design_catalog._whole_plots(entry)) == len(entry["runs"]["rows"]), entry["name"]


def test_an_entry_can_say_it_is_run_in_no_blocks_whatever_its_text_says():
    """Montgomery's smelting algorithms, analyzed as one factor: only a later problem calls the runs blocks."""
    entry = {
        "name": "smelting",
        "design": {
            "type": "single-factor design",
            "details": "a later problem takes the runs as blocks",
            "blocks": False,
        },
        "factors": [{"name": "algorithm", "type": "categorical", "levels": ["1", "2"]}],
        "runs": {"columns": ["algorithm", "y"], "rows": [["1", 4.9], ["2", 4.8]]},
    }
    record = design_catalog._published_record(entry, _SOURCE)
    assert (record["blocked"], record["blocks"]) == (False, None)
    assert design_catalog._published_record({**entry, "design": {"type": "in blocks"}}, _SOURCE)["blocked"]


def test_each_way_a_source_blocks_the_runs_is_a_record_of_its_own():
    """Davies's penicillin 2^5: in two blocks (weeks) in one example, in four (sets) in the next."""
    rows = [[a, w, s, 1.0] for a, w, s in zip([-1, 1] * 4, ["left", "right"] * 4, [1, 2, 3, 4] * 2, strict=True)]
    entry = {
        "name": "penicillin",
        "title": "Penicillin",
        "design": {"type": "2^1 in blocks", "blockings": ["Week", "Set"]},
        "factors": [{"name": "A", "low": -1, "high": 1, "type": "numeric"}, {"name": "Week"}, {"name": "Set"}],
        "runs": {"columns": ["A", "Week", "Set", "y"], "rows": rows},
    }
    weeks, sets = design_catalog._arrangements(entry)
    assert (weeks["name"], sets["name"], sets["title"]) == (
        "penicillin",
        "penicillin-in-4-blocks",
        "Penicillin, in 4 blocks",
    )
    for arranged, n in ((weeks, 2), (sets, 4)):
        record = design_catalog._published_record(arranged, _SOURCE)
        assert ([f["name"] for f in record["factors"]], record["n_blocks"]) == (["A"], n)
    assert design_catalog._published_record(entry, _SOURCE)["n_blocks"] == 2, (
        "the first arrangement, unless one is named"
    )


def test_the_fake_factors_of_a_go_ssd_are_no_factors_of_its_record():
    """Jones et al. (2020), Table 1: P1 to P3 are printed for their correlations; the design has 12 factors."""
    entry = next(e for e in reference_designs("jones-et-al-2020") if e["name"] == "jones2020-table-1-go-ssd-12-runs")
    record = design_catalog._published_record(entry, _SOURCE)
    assert [f["name"] for f in record["factors"]] == list("ABCDEFGHIJKL")
    assert (record["n_runs"], record["n_factors"], record["kind"], record["family"]) == (
        12,
        12,
        "design",
        "supersaturated",
    )
    unmarked = {**entry, "design": {k: v for k, v in entry["design"].items() if k != "fake_factors"}}
    assert design_catalog._published_record(unmarked, _SOURCE)["n_factors"] == 15


@pytest.mark.dataset
def test_the_catalog_lists_each_arrangement_once_under_its_own_name(records):
    ids = [r["id"] for r in records]
    assert len(ids) == len(set(ids))
    assert {"davies-penicillin-2-5", "davies-penicillin-2-5-in-4-blocks"} <= set(ids)


@pytest.mark.parametrize(
    ("text", "blocked"),
    [
        ("2^3 full factorial in two blocks", True),
        ("G being the heap of soil (a blocking factor confounded at the highest level)", True),
        ("One centre point, no replicates, no blocks.", False),
        ("Array 'nonfoldover' in the code block.", False),
        ("alpha = 1.633 is the orthogonal-blocking alpha (see expected)", False),
        ("defining relation I = ABC (stated in generators-defining-relationships-blocking.rst line 77)", False),
    ],
)
def test_only_words_that_say_a_design_is_run_in_blocks_mark_it_blocked(text, blocked):
    assert design_catalog._blocks({}, text, None) == (blocked, None)


def test_where_a_source_prints_an_entry_is_said_in_a_few_words():
    assert design_catalog._where(None) == ""
    assert design_catalog._where("Table 3, p. 12") == "Table 3, p. 12"
    assert design_catalog._where({"pages": "12", "tables": ["Table 2"], "figures": ["Figure 1"]}) == (
        "p. 12; Table 2; Figure 1"
    )
    assert design_catalog._where({"pages": "12-14"}) == "pp. 12-14"
    assert design_catalog._where({"section": "4.1"}) == "section 4.1"
    assert design_catalog._where({"section": "4.1", "figures": ["DOE-fig-Cube-plot (cube.png)"]}) == "Cube plot"


def test_the_few_words_name_three_tables_and_figures_and_count_the_rest():
    where = {"pages": "12-30", "tables": ["Table 1", "Table 2"], "figures": ["Figure 1", "Figure 2", "Figure 3"]}
    assert design_catalog._where(where) == "pp. 12-30; Table 1; Table 2; Figure 1; and 2 more tables and figures"
    assert design_catalog._where({**where, "figures": ["Figure 1", "Figure 2"]}).endswith("and 1 more table or figure")


@pytest.mark.parametrize(
    ("note", "name"),
    [
        ("Factor ranges (list-table at line 46, no caption): Factor / Low / Centre / High", "Factor ranges"),
        ("Coded runs in standard order (lines 29-39)", "Coded runs in standard order"),
        ("Grid table, lines 1075-1093 (Experiment, D, R, P, Taste)", "Table of Experiment, D, R, P and Taste"),
        (
            "Solution part 5: csv-table of the four no-profile days, lines 107-114",
            "Solution part 5: table of the four no-profile days",
        ),
        (
            "Recipe / True titer, g/L / Gain over current (list-table at line 538, no caption)",
            "A table: Recipe / True titer, g/L / Gain over current",
        ),
        ("untitled table (Lot of material, D, E), lines 139-151", "Table of Lot of material, D and E"),
        (":math:`R^2_Y` by component", "R^2_Y by component"),
        ("the same table, highly-fractionated-designs.rst lines 41-61 (Example 1)", "The same table of Example 1"),
        ("No table printed; the solution names experiments 5, 2, 3 and 8 of the table at lines 1075-1093", ""),
        ("Table 10.1", "Table 10.1"),
    ],
    ids=[
        "caption-then-headings",
        "caption-with-lines",
        "kind-and-columns",
        "csv-table",
        "headings-only",
        "untitled",
        "math-role",
        "a-source-file",
        "no-table",
        "a-printed-book-s-table",
    ],
)
def test_a_table_is_named_by_its_caption_or_its_columns(note, name):
    assert design_catalog.table_name(note) == name


@pytest.mark.dataset
def test_no_table_is_named_by_a_line_note_a_file_or_markup_and_other_sources_keep_theirs():
    """The book's tables lose their maintainers' notes; a printed book's "Table 10.1" is kept as printed."""
    entries = [*reference_experiments(), *reference_designs()]
    for entry in entries:
        for note in (entry.get("where") or {}).get("tables", []):
            name = design_catalog.table_name(note)
            if entry["source"] != "pid-book":
                assert name == note.strip().removesuffix("."), note
                continue
            assert not re.search(r"list-table|csv-table|grid table|\blines? \d|:math:|no caption|\.rst\b", name), note
            assert name or note.lower().startswith("no table printed"), note


def _entry(name: str) -> dict:
    """Return one entry of the reference catalog, an experiment or a design, by its name."""
    return next(e for e in [*reference_experiments(), *reference_designs()] if e["name"] == name)


def _book_figures() -> list[str]:
    """Return every figure the book's entries record, as their notes for the catalog's maintainers hold it."""
    return [f for e in reference_experiments("pid-book") + reference_designs("pid-book") for f in e["where"]["figures"]]


#: The estimability frontier's caption, as the book prints it.
FRONTIER = (
    "The estimability frontier N = k^2 + k + 1 for a foldover, against the parameter count of the full "
    "second-order model and the size of a definitive screening design"
)
#: The alt text of two of the book's figures that have no caption.
HISTOGRAM = "Histogram of the average B-minus-A difference over all randomization permutations"
CONTOURS = "Contour plot illustrating the one-factor-at-a-time search path"


@pytest.mark.parametrize(
    ("note", "name"),
    [
        (f"{FRONTIER} (../figures/doe/omars-estimability-frontier.png)", FRONTIER),
        (
            f"../figures/doe/single-experiment-randomization.png (no caption; alt '{HISTOGRAM}'), lines 244-248",
            HISTOGRAM,
        ),
        (f"DOE-fig-COST: ../figures/doe/COST-contours.png (no caption; alt '{CONTOURS}'), lines 31-36", CONTOURS),
        ("DOE-fig-Cube-plot (factorial-two-levels-two-variables-no-analysis.png)", "Cube plot"),
        ("factorial-two-level-surface-example-cropped.png (true response surface)", "True response surface"),
        ("../figures/doe/pareto-plot-pid.png (Pareto plot, lines 152-156)", "Pareto plot"),
        ("../figures/doe/central-composite-question.png (line 395): diagram of the design", "Diagram of the design"),
        (
            "Individual desirability for purity. ... (multi-response-desirability-functions.png, lines 283-290)",
            ("Individual desirability for purity"),
        ),
        ("../figures/doe/colour-pls-inversion.png", "Colour pls inversion"),
        ("Figure 1(a)", "Figure 1(a)"),
        ("Fig. 11-9", "Fig. 11-9"),
    ],
    ids=[
        "caption-then-path",
        "path-then-alt",
        "label-path-alt",
        "label-then-file",
        "file-then-description",
        "description-with-lines",
        "caption-after-colon",
        "caption-with-ellipsis",
        "bare-path",
        "a-book-s-figure-number",
        "an-abbreviated-figure-number",
    ],
)
def test_a_figure_is_named_by_its_caption_alt_text_description_or_label(note, name):
    assert design_catalog.figure_name(note) == name


@pytest.mark.dataset
def test_no_figure_of_the_book_is_named_by_a_path_a_line_note_or_a_label():
    """A note's provenance (its file, the lines that print it, its label's prefix) stays in the catalog's data."""
    notes = _book_figures()
    assert sum(".png" in note for note in notes) >= 98
    for note in notes:
        name = design_catalog.figure_name(note)
        assert name, note
        assert ".png" not in name, note
        assert "../" not in name, note
        assert not re.search(r"\blines? \d", name), note
        assert not name.startswith(("DOE-", "DOE_")), note


@pytest.mark.dataset
def test_a_book_entry_s_place_names_its_figures_and_keeps_its_section():
    where = _entry("omars-fed-batch-bioreactor")["where"]
    shown = design_catalog.shown_where(where)
    assert set(shown) == {"section", "tables", "figures"}, "the source file, its lines and commit stay out"
    assert shown["section"] == where["section"]
    assert shown["figures"][2] == "The thirty batches in run order"
    assert shown["tables"][0] == "Factor ranges", "the caption, without the note of its lines or its headings"
    assert "../" not in design_catalog._where(where)
    assert "list-table" not in design_catalog._where(where)
    assert design_catalog.shown_where("Table 4") == "Table 4"


@pytest.mark.dataset
@pytest.mark.parametrize(
    ("name", "url"),
    [
        (
            "omars-fed-batch-bioreactor",
            "https://learnche.org/pid/design-analysis-experiments/omars-worked-study#doe-omars-worked-study",
        ),
        (
            "rsm-central-composite",
            "https://learnche.org/pid/design-analysis-experiments/response-surface-methods#doe-central-composite-designs",
        ),
        ("bhh-pilot-plant-2-3", None),
    ],
    ids=["a-book-section", "a-label-with-underscores", "a-printed-book"],
)
def test_the_place_a_web_source_prints_an_entry_has_an_address(name, url):
    assert design_catalog.where_url(_entry(name)["where"]) == url


@pytest.mark.dataset
def test_a_handbook_entry_s_address_is_its_page():
    nist = reference_experiments("nist-ehandbook-ch5")[0]
    assert design_catalog.where_url(nist["where"]) == nist["where"]["url"]
    assert nist["where"]["url"].startswith("https://www.itl.nist.gov/")


@pytest.mark.parametrize(
    ("label", "anchor"),
    [
        ("DOE-omars-estimability-frontier", "doe-omars-estimability-frontier"),
        ("APPS_mixed_level_profile_case_study", "apps-mixed-level-profile-case-study"),
        ("DOE-fig--Odd  label__", "doe-fig-odd-label"),
    ],
)
def test_a_section_s_anchor_is_its_label_as_sphinx_writes_an_id(label, anchor):
    assert design_catalog._anchor(label) == anchor


@pytest.mark.dataset
def test_a_record_carries_its_applications_and_the_address_of_its_place():
    sources = reference_sources()
    book = design_catalog._published_record(_entry("biologic-drug-yield"), sources["pid-book"])
    assert book["topics"] == ["bioprocessing", "pharmaceuticals"]
    assert book["where_url"].startswith("https://learnche.org/pid/")
    pilot = design_catalog._published_record(_entry("bhh-pilot-plant-2-3"), sources["box-hunter-hunter-1978"])
    assert (pilot["topics"], pilot["where_url"]) == (["chemical-processes"], None)
    generated = _generated("lib-full-factorial-k3")[0]
    assert (generated["topics"], generated["where_url"]) == ([], None)
    assert "topics" in INDEX_FIELDS


def test_every_application_has_a_name_and_says_what_it_covers():
    topics = catalog_topics()
    assert set(topics) == set(reference_topics())
    assert all(t["label"] and t["description"] for t in topics.values())
    assert topics["general"]["label"] == design_catalog.GENERAL_LABEL
    assert topics["semiconductors"]["label"] == "Semiconductors and electronic assembly"


def test_an_entry_without_runs_or_factors_has_no_coded_runs():
    assert published_runs({"factors": [], "runs": None}) is None
    assert published_runs({"factors": [{"name": "x"}], "runs": {"columns": ["y"], "rows": [[1]]}}) is None


@pytest.mark.slow
@pytest.mark.dataset
def test_the_pilot_plant_experiment_is_described_as_box_hunter_and_hunter_print_it(records):
    record = next(r for r in records if r["id"] == "bhh-pilot-plant-2-3")
    assert record["family"] == "full_factorial"
    assert record["source"] == "box-hunter-hunter-1978"
    assert record["year"] == 1978
    assert record["added"] == "2026-10-14"
    assert record["kind"] == "experiment"
    assert (record["n_runs"], record["n_factors"], record["n_numeric"], record["n_categorical"]) == (8, 3, 2, 1)
    assert record["models"] == {"main_effects": True, "interactions": True, "quadratic": False}
    assert record["where"].startswith("pp. 307-324")
    assert record["response_values"]["y"] == [60, 72, 54, 68, 52, 83, 45, 80]


def test_a_study_of_one_factor_its_source_compares_as_levels_takes_it_as_categorical():
    """Montgomery's plasma etching compares four RF powers, C(power): the catalog takes power as its four levels."""
    power = {"name": "power", "type": "numeric", "low": 160, "high": 220, "levels": [160, 180, 200, 220]}
    compared = {"expected": [{"check": {"kind": "anova_f", "model": "C(power)"}}]}
    assert design_catalog._compared_as_levels(compared, [power]) == [{**power, "type": "categorical"}]
    fitted = {"expected": [{"check": {"kind": "r_squared", "model": "power + I(power ** 2)"}}]}
    assert design_catalog._compared_as_levels(fitted, [power]) == [power], "a curve in power takes it as a number"
    two = [power, {**power, "name": "time"}]
    assert design_catalog._compared_as_levels(compared, two) == two, "a study of one factor only"
    ends = {**power, "levels": [160, 220]}
    assert design_catalog._compared_as_levels(compared, [ends]) == [ends], "two levels are a numeric factor's ends"


def test_an_entry_is_named_for_what_it_holds():
    """A design and its results, a design alone, one sample with nothing varied, or facts about designs."""
    sample = {"runs": {"columns": ["No.", "y"], "rows": [[1, 2.0], [2, 2.5]]}, "responses": [{"name": "y"}]}
    assert design_catalog._kind({"responses": [{"name": "y"}]}, [{"name": "A"}]) == "experiment"
    assert design_catalog._kind({}, [{"name": "A"}]) == "design"
    assert design_catalog._kind(sample, []) == "sample"
    assert design_catalog._kind({"runs": None}, []) == "facts"


def test_a_fraction_named_only_by_its_generators_is_made_from_them_in_standard_order():
    entry = {
        "design": {"type": "2^(5-2) fractional factorial"},
        "expected": [
            {"check": {"kind": "aliases", "term": "A", "k": 5, "generators": ["D=AB", "E=AC"]}},
            {"check": [{"kind": "resolution", "k": 5, "generators": ["D=AB", "E=AC"]}, {"manual": "a count"}]},
        ],
    }
    factors, runs, generators = design_catalog._named_fraction(entry)
    assert [f["name"] for f in factors] == list("ABCDE")
    assert {(f["low"], f["high"], f["type"]) for f in factors} == {(-1, 1, "numeric")}
    assert generators == ["D=AB", "E=AC"]
    base = [[a, b, c] for c in (-1, 1) for b in (-1, 1) for a in (-1, 1)]
    assert runs[:, :3].tolist() == base, "standard order: A alternates fastest"
    assert (runs[:, 3] == runs[:, 0] * runs[:, 1]).all()
    assert (runs[:, 4] == runs[:, 0] * runs[:, 2]).all()


def test_only_an_entry_naming_one_fraction_is_made_and_a_factor_named_by_a_digit_is_written_x1():
    def entry(kind: str, *named: tuple[list[str] | None, list[str]]) -> dict:
        checks = [{"k": 6, "generators": g, **({"factors": f} if f else {})} for f, g in named]
        return {"design": {"type": kind}, "expected": [{"check": c} for c in checks]}

    digits = ["1", "2", "3", "4", "5", "6"]
    nair = entry("2^(6-2) fractional factorial", (digits, ["5=123", "6=234"]), (digits, ["5=123", "6=234"]))
    assert [f["name"] for f in design_catalog._named_fraction(nair)[0]] == [f"X{d}" for d in digits]
    two = entry("2^(6-2) fractional factorial", (None, ["E=ABC", "F=BCD"]), (None, ["E=ABD", "F=ACD"]))
    assert design_catalog._named_fraction(two) is None, "two fractions compared: no one design"
    family = entry("two-level designs in six factors", (None, ["F=-ABCDE"]))
    assert design_catalog._named_fraction(family) is None, "a remark about a family names no design"


@pytest.mark.slow
@pytest.mark.dataset
def test_the_catalogue_tells_its_designs_from_single_samples_and_facts_about_designs(records):
    """Montgomery's Problem 2.8 measures one sample, his Table 7.9 lists blocking arrangements."""
    published = {r["id"]: r for r in records if r["collection"] == "published"}
    assert published["montgomery-problem-2-8"]["kind"] == "sample"
    assert published["montgomery-blocking-arrangements"]["kind"] == "facts"
    for record in published.values():
        if not record["factors"]:
            assert record["kind"] in {"facts", "sample"}, record["id"]
            assert (record["kind"] == "sample") == bool(record["response_values"]), record["id"]
    table_x = published["montgomery-table-x-2-5-2"]
    assert (table_x["kind"], table_x["runs_from"], table_x["n_runs"], table_x["n_factors"]) == (
        "design",
        ["D=AB", "E=AC"],
        8,
        5,
    )
    assert published["montgomery-2-7-2-choices"]["runs_from"] is None, "three fractions compared, none made"
    assert sum(bool(r["runs_from"]) for r in published.values()) == 49


def test_a_table_of_effects_printed_beside_a_fraction_named_by_its_generators_is_no_run_s_results(records):
    """Box and Draper's Exercise 5.14 prints the 15 effects of a 2^(5-1) it names by E = ABCD, not its 16 runs."""
    exercise = next(r for r in records if r["id"] == "box-draper-5-exercise-5-14")
    assert (exercise["runs_from"], len(exercise["coded_runs"])) == (["E=ABCD"], 16)
    assert exercise["response_values"] == {}
    assert not exercise["has_responses"]


# --------------------------------------------------------------------------- generated designs
def test_every_generated_design_has_a_name_of_its_own():
    assert len(GENERATED) > 100
    families = {spec["design_type"] for spec in GENERATED}
    assert {"full_factorial", "fractional_factorial", "dsd", "omars", "ccd", "box_behnken", "taguchi"} <= families


@pytest.mark.slow
def test_generated_records_are_the_designs_the_library_makes(records):
    generated = [r for r in records if r["collection"] == "generated"]
    assert 100 < len(generated) <= len(GENERATED), "options that make one design keep it once"
    ids = [r["id"] for r in records]
    assert len(set(ids)) == len(ids), "each design has an id of its own"
    dsd = next(r for r in generated if r["id"] == "lib-dsd-k6")
    assert (dsd["n_runs"], dsd["n_centre"], dsd["family"]) == (13, 1, "dsd")
    ccd = next(r for r in generated if r["id"] == "lib-ccd-k2-rotatable")
    assert ccd["levels"] == [5, 5], "the axial runs add two levels to the cube's two and the center"
    assert all(r["source"] is None and r["year"] is None for r in generated)


@pytest.mark.parametrize("array", ORTHOGONAL_ARRAY_NAMES)
def test_an_orthogonal_array_s_record_describes_the_array_and_not_straight_lines(array):
    """EX3-03: every contrast among a column's levels is in the model: an L9 or an L18 has no run to spare.

    In an array of strength 2 the contrasts of the columns are orthogonal, and each run's leverage is
    1/N for the mean and (L - 1)/N for a column of L levels: the same for every run, and 1 when the
    contrasts take all N runs.
    """
    spec = next(s for s in GENERATED if s.get("array") == array)
    record = design_catalog._generated_record(spec)
    levels = [len(set(column)) for column in orthogonal_array(array).T]
    coefficients, runs = 1 + sum(count - 1 for count in levels), record["n_runs"]
    assert record["models"]["main_effects"] is True
    assert record["runs_per_parameter"] == round(runs / coefficients, 2)
    assert record["leverage"] == [pytest.approx(coefficients / runs, abs=1e-4)] * runs
    assert record["survives_run_loss"] is (runs > coefficients)
    assert record["critical_runs"] == (0 if runs > coefficients else runs)
    assert [f["type"] for f in record["factors"]] == ["numeric" if n == 2 else "categorical" for n in levels]
    assert [f.get("levels") for f in record["factors"]] == [None if n == 2 else list(range(n)) for n in levels]
    assert (record["n_numeric"], record["n_categorical"]) == (levels.count(2), len(levels) - levels.count(2))


def test_a_categorical_factor_of_more_labels_leaves_no_projectivity():
    """Which two of twenty parts sit at -1 and +1 is arbitrary, so their combinations count for nothing."""
    parts = np.repeat(np.linspace(-1, 1, 20), 6)
    operators = np.tile(np.repeat([-1.0, 0.0, 1.0], 2), 20)
    gauge = design_facets(np.column_stack([parts, operators]), ["categorical", "categorical"])
    assert gauge["projectivity"] is None
    cube = np.array([[a, b] for a in (-1.0, 1.0) for b in (-1.0, 1.0)])
    assert design_facets(cube, ["categorical", "numeric"])["projectivity"] == 2, "two labels are two levels"


@pytest.mark.slow
def test_generated_records_carry_the_measures_of_their_runs(records):
    by_id = {r["id"]: r for r in records}
    dsd = by_id["lib-dsd-k6"]
    assert (dsd["quadratic_projection"], dsd["projectivity"]) == (3, None)
    assert (dsd["run_loss_model"], dsd["survives_run_loss"]) == ("main_effects", True)
    pb = by_id["lib-plackett-burman-k11"]
    assert (pb["survives_run_loss"], pb["critical_runs"], pb["projectivity"]) == (False, 12, 3)
    assert len(pb["leverage"]) == 12


@pytest.mark.slow
@pytest.mark.dataset
def test_one_design_printed_in_several_places_is_one_class(records):
    """Box, Hunter and Hunter's pilot plant is a 2^3 factorial: the class of the one the library makes."""
    by_id = {r["id"]: r for r in records}
    assert by_id["bhh-pilot-plant-2-3"]["design_class"] == by_id["lib-full-factorial-k3"]["design_class"]
    assert by_id["lib-full-factorial-k3"]["design_class"] != by_id["lib-fractional-factorial-k4-res4"]["design_class"]
    assert by_id["bhh-plant-trial-two-methods"]["design_class"] is not None
    assert all(r["design_class"] is None for r in records if not r["glyph"])


@pytest.mark.slow
@pytest.mark.dataset
def test_every_record_carries_every_field_the_page_reads(records):
    for record in records:
        missing = set(INDEX_FIELDS) - set(record)
        assert not missing, f"{record['id']} lacks {missing}"
        assert record["n_runs"] is None or record["n_runs"] >= 1, record["id"]
        if record["glyph"]:
            assert len(record["glyph"]) == min(record["n_runs"], GLYPH_ROWS) * record["n_factors"], record["id"]


# --------------------------------------------------------------------------- checks and sources
def test_an_entry_s_printed_numbers_are_counted_by_what_their_checks_say():
    entry = {
        "expected": [
            {"check": {"kind": "coefficient"}},
            {"check": [{"kind": "anova"}, {"kind": "anova", "disagreement": "the book rounds twice"}]},
            {"check": {"manual": "printed in words"}},
        ]
    }
    assert printed_checks(entry) == {"printed": 4, "checked": 3, "agree": 2, "explained": 1}


@pytest.mark.slow
@pytest.mark.dataset
def test_the_counts_are_what_the_reproduce_report_finds():
    """The counts read from the catalog are the report's, since the tests make every check agree or explain it."""
    report = reproduce_reference_catalog("ullmann-doe-2012")
    published = {r["id"]: r for r in catalog_records("published") if r["source"] == "ullmann-doe-2012"}
    for name, rows in report.groupby("experiment"):
        checked = rows[rows["checked"].astype(bool)]
        assert published[name]["checks"] == {
            "printed": len(rows),
            "checked": len(checked),
            "agree": int(checked["agrees"].astype(bool).sum()),
            "explained": int(checked["disagreement"].notna().sum()),
        }, name


def test_generated_records_count_no_checks():
    assert all(r["checks"] is None for r in catalog_records("generated"))


def test_an_unknown_collection_is_refused():
    with pytest.raises(ValueError, match="Unknown collection 'all'"):
        catalog_records("all")  # type: ignore[arg-type]


def test_each_source_carries_its_citation_and_terms():
    sources = catalog_sources()
    assert sources["box-hunter-hunter-1978"]["year"] == 1978
    assert sources["jones-nachtsheim-2013"]["doi"] == "10.1080/00224065.2013.11917921"
    assert all(source["cite"] and source["rights"] for source in sources.values())
    assert sources["box-hunter-hunter-1978"]["short"] == "Box, Hunter and Hunter"
    assert sources["davies-1956"]["short"] == "Davies"
    assert sources["schmidt-launsby-2000"]["short"] == "Schmidt and Launsby"
    assert all(0 < len(source["short"]) <= 50 for source in sources.values())


# --------------------------------------------------------------------------- searching the catalog
@pytest.mark.slow
@pytest.mark.dataset
def test_a_search_keeps_the_designs_that_pass_every_filter():
    found = search_catalog(min_factors=6, max_factors=6, max_runs=17, min_quadratic_projection=3)
    assert {d["family"] for d in found} == {"dsd", "omars"}
    assert [d["n_runs"] for d in found] == sorted(d["n_runs"] for d in found), "the fewest runs first"
    assert all(d["url"] == f"{CATALOG_URL}#d={d['id']}" for d in found)
    published = search_catalog(text="pilot plant", collection="published", has_results=True)
    assert "bhh-pilot-plant-2-3" in {d["id"] for d in published}
    pilot = next(d for d in published if d["id"] == "bhh-pilot-plant-2-3")
    assert pilot["source_short"] == "Box, Hunter and Hunter (1978)"
    assert pilot["same_design"] >= 1, "the 2^3 factorial is printed in many places"


@pytest.mark.slow
@pytest.mark.dataset
def test_a_year_keeps_published_designs_and_the_newest_come_first():
    found = search_catalog(year_from=2019, sort="newest")
    assert found
    assert all(d["collection"] == "published" and d["year"] >= 2019 for d in found)
    assert [d["year"] for d in found] == sorted((d["year"] for d in found), reverse=True)


@pytest.mark.slow
@pytest.mark.dataset
def test_an_application_keeps_the_published_designs_that_list_it():
    food = search_catalog(topics=["food-beverages"])
    assert food
    assert all("food-beverages" in d["topics"] and d["collection"] == "published" for d in food)
    either = {d["id"] for d in search_catalog(topics=("food-beverages", "semiconductors"))}
    assert either == {d["id"] for d in food} | {d["id"] for d in search_catalog(topics=["semiconductors"])}
    assert "biologic-drug-yield" in {d["id"] for d in search_catalog(topics=["pharmaceuticals"])}, "its second topic"
    general = search_catalog(topics=["general"], collection="generated")
    assert general == [], "a generated design has no application"


@pytest.mark.slow
@pytest.mark.dataset
def test_a_word_of_an_application_s_name_finds_its_designs_and_each_carries_its_place():
    listed = {d["id"] for d in search_catalog(topics=["semiconductors"])}
    assert listed <= {d["id"] for d in search_catalog(text="semiconductors")}
    book = next(d for d in search_catalog(text="omars-fed-batch-bioreactor"))
    assert book["where_url"].endswith("#doe-omars-worked-study")
    assert "../" not in book["where"]


def test_a_search_refuses_a_family_or_model_the_catalog_does_not_have():
    with pytest.raises(ValueError, match=r"Unknown families \['nope'\]"):
        search_catalog(families=["nope"])
    with pytest.raises(ValueError, match="Unknown model 'cubic'"):
        search_catalog(model="cubic")
    with pytest.raises(ValueError, match=r"Unknown applications \['cooking'\]: choose from agriculture"):
        search_catalog(topics=["cooking"])


def test_a_search_takes_a_query_whose_fields_named_ones_replace_and_refuses_a_misspelt_one():
    query = CatalogQuery(families=("dsd",), sort="factors")
    assert dataclasses.replace(query, max_runs=13).families == ("dsd",)
    with pytest.raises(TypeError, match="min_factor"):
        search_catalog(query, min_factor=3)


def test_the_search_tool_is_registered_with_a_strict_schema():
    from process_improve.tool_spec import discover_tools, get_tool_specs

    discover_tools()
    spec = {s["name"]: s for s in get_tool_specs()}["search_design_catalog"]
    assert spec["category"] == "experiments"
    assert spec["input_schema"]["additionalProperties"] is False
    assert "https://factori.al/catalog/" in spec["description"]
    named = re.findall(r"'([a-z-]+)'", spec["input_schema"]["properties"]["topics"]["description"])
    assert named, "the schema names applications an agent can choose"
    assert set(named) <= set(catalog_topics()), "each one the catalog has"


@pytest.mark.slow
@pytest.mark.dataset
def test_the_search_tool_returns_designs_with_their_pages():
    from process_improve.tool_spec import execute_tool_call

    found = execute_tool_call("search_design_catalog", {"families": ["box_behnken"], "max_factors": 3, "limit": 2})
    assert found["count"] >= found["shown"] == len(found["designs"]) == 2
    assert all(d["family"] == "box_behnken" and d["url"].startswith(CATALOG_URL) for d in found["designs"])
    assert execute_tool_call("search_design_catalog", {"families": ["nope"]})["error"].startswith("Unknown families")
    food = execute_tool_call("search_design_catalog", {"topics": ["food-beverages"], "limit": 50})
    assert food["count"] == len(search_catalog(topics=["food-beverages"])) > 0, "the tool filters as search_catalog"
    assert all("food-beverages" in d["topics"] for d in food["designs"])


# --------------------------------------------------------------------------- comparing designs
def _generated(*ids: str) -> list[dict]:
    """Return the generated records with these ids, made one by one."""
    return [design_catalog._generated_record(s) for s in GENERATED if design_catalog._spec_id(s) in ids]


def test_each_design_is_scored_as_compare_designs_scores_it_alongside_others():
    ccd, bbd = _generated("lib-ccd-k3-face-centered", "lib-box-behnken-k3")
    scored = catalog_comparisons([ccd, bbd])
    direct = compare_designs({r["id"]: np.array(r["coded_runs"], dtype=float) for r in (ccd, bbd)}, "quadratic").values
    for record in (ccd, bbd):
        values = scored[record["id"]]["quadratic"]
        label = f"{record['id']} [n={record['n_runs']}]"
        assert values["fits"] is True
        assert values["i"] == pytest.approx(direct[label]["i"], rel=1e-3)
        assert values["max_r"] == pytest.approx(direct[label]["max_r"], rel=1e-3)
        assert len(values["fds"]) == 21
        assert set(values) == {m.key for m in MEASURES} | {"rank", "fds"}


def test_a_model_a_design_cannot_fit_is_scored_as_such_without_a_curve():
    cube = _generated("lib-full-factorial-k3")
    values = catalog_comparisons(cube)["lib-full-factorial-k3"]
    assert values["interactions"]["fits"] is True
    assert values["quadratic"]["fits"] is False
    assert values["quadratic"]["fds"] is None
    assert values["quadratic"]["g"] is None


def test_designs_with_other_factors_or_missing_settings_are_not_scored():
    mixture = _generated("lib-mixture-k3-linear")
    gap = {**_generated("lib-full-factorial-k3")[0], "id": "gap"}
    gap["coded_runs"] = [[None, *row[1:]] if i == 0 else row for i, row in enumerate(gap["coded_runs"])]
    assert catalog_comparisons([*mixture, gap]) == {}


# --------------------------------------------------------------------------- errata, the feed, next steps
@pytest.mark.dataset
def test_every_number_known_not_to_reproduce_is_an_erratum_with_its_reason():
    errata = catalog_errata()
    explained = sum(printed_checks(e)["explained"] for e in [*reference_experiments(), *reference_designs()])
    assert len(errata) == explained
    pilot = next(e for e in errata if e["id"] == "bhh-plant-trial-two-methods" and e["what"] == "std_error")
    assert (pilot["printed"], pilot["where"], pilot["rounding"]) == ("1.16", "p. 73", True)
    assert "already rounded" in pilot["reason"]


@pytest.mark.parametrize(
    ("where", "said"),
    [
        ({"page": 73, "quote": "..."}, "p. 73"),
        ({"pdf_page": 4}, "PDF p. 4"),
        ({"quiz": "Week 3", "question": "q2"}, "quiz Week 3, question q2"),
        ({"file": "doe.rst", "line": 120}, "doe.rst, line 120"),
        ({"file": "doe.rst"}, "doe.rst"),
        ({"url": "https://example.org"}, ""),
        ("Table 4", "Table 4"),
        (None, ""),
    ],
)
def test_where_an_erratum_is_printed_is_said_in_a_few_words(where, said):
    assert design_catalog._errata_where(where) == said


# --------------------------------------------------------------------------- how closely each case reproduces
@pytest.mark.parametrize(
    ("printed", "found", "error"),
    [
        ("12.0", "14.9717", 0.24764),
        ("13,075", "13075", 0.0),  # a thousands separator
        ("99.9%", "100", 0.001),
        ("< 0.05", "0.051", 0.02),  # a bound is held to its number
        ("IV", "5", 0.25),  # a resolution as a Roman numeral
        ([[1.0, 2.0], [4.0, 8.0]], "[[1.0, 2.0],\n [4.0, 8.4]]", 0.05),  # a matrix: its worst entry
        ([1.0, 2.0], "[1.0, 2.0, 3.0]", None),  # another shape
        ("WC, RP, WC", "AM, PR", None),  # an alias chain is no number
        ("0", "0.004", None),  # a printed zero leaves no scale
    ],
)
def test_a_difference_is_a_fraction_of_the_printed_number(printed, found, error):
    got = design_catalog._relative_error(printed, found)
    assert got == pytest.approx(error, abs=1e-5) if error is not None else got is None


def test_a_number_printed_as_arithmetic_is_worked_out():
    assert design_catalog._relative_error("(57 + 83) / 2", "77", expression=True) == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("errors", "tier"),
    [
        ([], "reproduced"),
        ([0.0], "within_1"),  # a difference below the six figures the library reports still differs
        ([0.01], "within_1"),
        ([0.002, 0.03], "within_5"),
        ([0.002, 0.06], "not_reproduced"),
        ([0.002, None], "not_reproduced"),
    ],
)
def test_a_case_falls_in_the_best_tier_that_holds_its_worst_number(errors, tier):
    assert design_catalog._tier(errors) == tier


def test_a_source_s_form_is_read_from_what_the_catalogue_records_of_it():
    sources = reference_sources()
    forms = {key: design_catalog.source_form(source) for key, source in sources.items()}
    assert set(forms.values()) == set(design_catalog.SOURCE_FORMS)
    assert forms["montgomery-2013"] == forms["pid-book"] == "book"
    assert forms["fries-hunter-1980"] == forms["goos-2025"] == "paper"
    assert forms["ullmann-doe-2012"] == forms["nist-ehandbook-ch5"] == forms["efi-mooc-quizzes"] == "other"


def test_each_case_says_how_closely_it_reproduces_and_why_a_number_differs():
    cases = {case["id"]: case for case in design_catalog.catalog_reproduction("lenth-1989")}
    assert {case["source"] for case in cases.values()} == {"lenth-1989"}
    isatin, tensile = cases["lenth-example-iv-isatin-yield"], cases["lenth-example-ii-tensile-strength"]
    assert (isatin["tier"], isatin["worst"], isatin["differs"]) == ("reproduced", 0.0, [])
    # The paper misprints an alias chain and the ME of a footnote: both stay listed, and neither holds the case back.
    causes = {number["what"]: number["cause"] for number in tensile["differs"]}
    assert causes == {
        "aliases": "source_error",
        "ME": "source_error",
        ".495th quantile of |C|, in units of tau": "source_rounding",
    }
    assert tensile["tier"] == "within_1"
    assert tensile["worst"] == pytest.approx(0.00247, abs=1e-5), (
        "the quantile's rounded label, the only difference held"
    )
    me = next(number for number in tensile["differs"] if number["what"] == "ME")
    assert (me["printed"], me["where"]) == (".56", "p. 471")
    assert me["error"] == pytest.approx(0.0328, abs=1e-4)
    assert "misprint" in me["reason"]
    assert tensile["unchecked"] == {"not_a_result": 7}
    assert tensile["missing"] == []
    assert (
        len(tensile["differs"])
        == printed_checks(next(e for e in reference_experiments("lenth-1989") if e["name"] == tensile["id"]))[
            "explained"
        ]
    )


def test_the_feed_is_atom_with_an_entry_per_source_newest_first():
    records = [
        {
            "collection": "published",
            "source": "davies-1956",
            "added": "2026-10-14",
            "checks": {"printed": 5, "checked": 4},
        },
        {"collection": "published", "source": "davies-1956", "added": "2026-10-14", "checks": None},
        {
            "collection": "published",
            "source": "goos-2025",
            "added": "2026-10-13",
            "checks": {"printed": 2, "checked": 2},
        },
        {"collection": "published", "source": "pid-book", "added": None, "checks": None},
        {"collection": "generated", "source": None, "added": None, "checks": None},
    ]
    feed = ET.fromstring(catalog_feed(records).encode())  # noqa: S314 - the feed the library just wrote
    atom = "{http://www.w3.org/2005/Atom}"
    assert feed.tag == f"{atom}feed"
    for required in ("title", "id", "updated", "author"):
        assert feed.find(f"{atom}{required}") is not None
    entries = feed.findall(f"{atom}entry")
    assert [e.find(f"{atom}id").text for e in entries] == [
        f"{CATALOG_URL}#src=davies-1956",
        f"{CATALOG_URL}#src=goos-2025",
    ]
    assert feed.find(f"{atom}updated").text == "2026-10-14T00:00:00Z"
    assert entries[0].find(f"{atom}title").text.endswith(": 2 designs and experiments")
    assert "5 printed numbers, 4 of them recomputed" in entries[0].find(f"{atom}summary").text


def test_a_family_one_design_type_makes_is_described_by_the_knowledge_base():
    """The knowledge base of design types says what such a family is: the catalog keeps no second copy of it."""
    from process_improve.experiments.knowledge.engine import load_knowledge_graph

    families = catalog_families()
    types = load_knowledge_graph().design_types
    assert families["full_factorial"]["description"].startswith("A design that runs every combination of the levels")
    assert "\n" not in families["dsd"]["description"]
    assert families["plackett_burman"]["watch_for"][0].startswith("Interactions cannot be estimated"), "its own"
    assert (
        families["plackett_burman"]["use_when"][0] == "From 6 to 47 factors are to be screened for the few that matter"
    )
    # Taguchi's arrays are the family "orthogonal_array", and generate_design's type "taguchi".
    assert families["orthogonal_array"]["description"].startswith("A table of runs, such as L8, L9 or L18")
    assert families["orthogonal_array"]["use_when"] == types["taguchi"].suitable_for
    for key, design_type in design_catalog._DESIGN_TYPES.items():
        assert design_type in types, f"{key}: the knowledge base has no entry for {design_type}"
        assert not FAMILIES[key].about, f"{key}: its words are the knowledge base's"
        assert not FAMILIES[key].use_when, f"{key}: its words are the knowledge base's"
        # A caution is not always a disadvantage: the design's disadvantages, then the family's own cautions.
        assert families[key]["watch_for"] == [*types[design_type].disadvantages, *FAMILIES[key].watch_for], key
    assert FAMILIES["orthogonal_array"].watch_for[0].startswith("L4, L8 and L16 are two-level fractional factorials")
    assert not any("Plackett-Burman" in line for line in types["taguchi"].disadvantages), "a fact, not a disadvantage"


def test_a_family_no_one_design_type_makes_says_what_it_is_in_its_own_words():
    """A family of several design types, an arrangement of other designs' runs, or a group of the catalog.

    ``generate_design`` has no design type named for an optimal design of any criterion, a Latin square, a
    block design or a split plot, so the knowledge base of design types has no entry for one. "Other" is a
    mixed group, and says what it holds.
    """
    families = catalog_families()
    own = {key for key, family in FAMILIES.items() if family.about}
    assert own == {"optimal", "latin_square", "block_design", "split_plot", "comparison", "other"}
    assert own == set(FAMILIES) - set(design_catalog._DESIGN_TYPES)
    assert families["latin_square"]["description"].startswith("A design that tests one factor while blocking on two")


def test_every_family_s_words_fit_its_card():
    """A reader who meets a Taguchi array or a split plot for the first time is told what it is, by its family.

    Each family says what it is, when it is used and what to watch for. A phrase of the two lists is one line
    of a card: it starts with a capital or a number, has no period, and is at most 110 characters. A card stays
    a card: what the family is in at most 300 characters, and at most four lines to a list.
    """
    for key, family in catalog_families().items():
        assert family["description"].endswith("."), key
        assert len(family["description"]) <= 300, key
        assert "\u2014" not in family["description"], key
        if key == "other":
            assert family["use_when"] == family["watch_for"] == [], "a mixed group has no one use"
            continue
        assert 1 <= len(family["use_when"]) <= 4, key
        assert 1 <= len(family["watch_for"]) <= 4, key
        for phrase in [*family["use_when"], *family["watch_for"], *(step["how"] for step in family["next"])]:
            assert not phrase[0].islower(), f"{key}: {phrase}"
            assert not phrase.endswith("."), f"{key}: a phrase of a list, with no period: {phrase}"
            assert len(phrase) <= 110, f"{key}: one line of a card: {phrase}"


def test_a_family_says_which_families_it_can_lead_to():
    families = catalog_families()
    assert {"family": "ccd", "how": "Add center points and axial points, to estimate curvature"} in families[
        "full_factorial"
    ]["next"]
    assert families["latin_square"]["next"] == []
    # A step names a design type, and leads to the family that type's designs are in.
    assert [step["family"] for step in families["orthogonal_array"]["next"]] == ["fractional_factorial", "ccd"]
    assert "orthogonal_array" not in design_catalog._DESIGN_TYPES.values(), "the type is named taguchi"
    assert all(step["family"] in FAMILIES for f in families.values() for step in f["next"])
