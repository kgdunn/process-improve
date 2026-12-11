"""Tests for mixture blends in ratio variables and in component amounts (#973 M5, M6)."""

from __future__ import annotations

import doctest
import importlib
import itertools
import math
import time
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import (
    Factor,
    generate_design,
    project_mixture,
    proportions_to_ratios,
    ratios_to_proportions,
)

ENAMEL = {"r1": ("x2", "x1"), "r2": ("x2", "x3")}


def lattice(n_components: int, degree: int) -> pd.DataFrame:
    """Return the {q, m} simplex lattice: every blend whose proportions are multiples of 1/m."""
    blends = [p for p in itertools.product(range(degree + 1), repeat=n_components) if sum(p) == degree]
    return pd.DataFrame(np.array(blends) / degree, columns=[f"x{i + 1}" for i in range(n_components)])


# --------------------------------------------------------------------------- ratio variables
@pytest.mark.parametrize(
    ("r2", "expected"),
    [(0.60, [0.333, 0.250, 0.417]), (0.75, [0.364, 0.273, 0.364])],
)
def test_the_enamel_ratios_give_the_printed_blends(r2: float, expected: list[float]) -> None:
    """Box and Draper (2007), Section 18.2: x1 = r2 / r, x2 = r1 r2 / r, x3 = r1 / r."""
    blends = ratios_to_proportions(pd.DataFrame({"r1": [0.75], "r2": [r2]}), ENAMEL)
    found = blends[["x1", "x2", "x3"]].iloc[0].to_numpy()
    r = 0.75 + r2 + 0.75 * r2
    np.testing.assert_allclose(found, [r2 / r, 0.75 * r2 / r, 0.75 / r])
    np.testing.assert_allclose(found.round(3), expected)


def test_a_chain_of_ratios_goes_there_and_back() -> None:
    definition = {"a": ("x3", "x1"), "b": ("x2", "x3"), "c": ("x4", "x2"), "d": ("x4", "x5")}
    ratios = pd.DataFrame(np.random.default_rng(0).uniform(0.1, 5, (20, 4)), columns=list("abcd"), index=range(5, 25))
    blends = ratios_to_proportions(ratios, definition, total=100)
    assert list(blends.columns) == ["x3", "x1", "x2", "x4", "x5"]
    assert list(blends.index) == list(ratios.index)
    np.testing.assert_allclose(blends.sum(axis=1), 100)
    pd.testing.assert_frame_equal(proportions_to_ratios(blends, definition), ratios)


CAKES = {"r1": ("x1", ["x2", "x3", "x4", "x5"]), "r2": ("x2", ["x3", "x4", "x5"]), "r3": ("x3", ["x4", "x5"])}
CAKES["r4"] = ("x4", "x5")


def test_ratios_of_sums_give_the_blend_that_the_nested_ratios_fix() -> None:
    """Box and Draper (2007), Eq. 18.2.7: each ratio divides one ingredient by the sum of those after it."""
    ratios = pd.DataFrame({"r1": [0.013, 0.010], "r2": [0.084, 0.075], "r3": [0.429, 0.399], "r4": [1.262, 1.077]})
    blends = ratios_to_proportions(ratios, CAKES)
    np.testing.assert_allclose(blends.iloc[0], [0.012833, 0.076496, 0.273392, 0.355546, 0.281732], atol=5e-7)
    # Kissell and Marshall's run at the levels 2, 2, 2, 2, whose batter Box and Draper print to within 0.0001.
    np.testing.assert_allclose(blends.iloc[1], [0.0099, 0.0691, 0.2626, 0.3414, 0.3170], atol=1e-4)
    pd.testing.assert_frame_equal(proportions_to_ratios(blends, CAKES), ratios)


def test_components_named_by_numbers_convert() -> None:
    """A DataFrame's columns are often integers: a side that is not a list is one component, whatever its name."""
    blends = ratios_to_proportions(pd.DataFrame({"r1": [2.0]}), {"r1": (0, 1)})
    np.testing.assert_allclose(blends[[0, 1]].to_numpy(), [[2 / 3, 1 / 3]])
    with pytest.raises(ValueError, match="divides by '1 \\+ 2'"):
        proportions_to_ratios(pd.DataFrame({0: [1.0], 1: [0.0], 2: [0.0]}), {"r1": (0, [1, 2]), "r2": (1, 2)})


def test_a_component_that_is_only_part_of_a_sum_can_be_zero() -> None:
    """x1 = r1 (x2 + x3) and x2 = r2 x1 leave x3 = 0 when r1 r2 = 1."""
    definition = {"r1": ("x1", ["x2", "x3"]), "r2": ("x2", "x1")}
    blends = ratios_to_proportions(pd.DataFrame({"r1": [2.0], "r2": [0.5]}), definition)
    np.testing.assert_allclose(blends.to_numpy(), [[2 / 3, 1 / 3, 0.0]], atol=1e-15)
    assert (blends.to_numpy() >= 0).all()
    assert ratios_to_proportions(pd.DataFrame({"r1": [], "r2": []}), definition).shape == (0, 3)


@pytest.mark.parametrize(
    ("definition", "ratios", "match"),
    [
        (
            {"r1": ("x1", ["x2", "x3"]), "r2": ("x2", ["x1", "x3"])},
            [10.0, 10.0],
            r"No blend has the ratios of rows \[0\]",
        ),
        ({"r1": ("x1", ["x2", "x3"]), "r2": (["x2", "x3"], "x1")}, [2.0, 0.5], "say the same thing"),
        # Two ratios of x1 to x2 that disagree solve to x1 = x2 = 0, where neither holds.
        (
            {"r1": ("x1", "x2"), "r2": (["x1", "x2", "x3"], "x4"), "r3": ("x1", "x2")},
            [2.0, 1.0, 3.0],
            "contradict each other",
        ),
        # x4 = 1e-24 and x5 = 1e-12 are rounding error in a solve of proportions near 1, and lose the ratio r4.
        (CAKES, [1e-12, 1e-12, 1e12, 1e-12], "too far from 1"),
        # x2 and x3 are only ever summed: every split of their sum has these ratios, and solve gave one of them.
        *(
            ({"r1": ("x1", ["x2", "x3"]), "r2": ("x4", "x1"), "r3": ("x4", ["x2", "x3"])}, [r1, 1.7, 1.87], "only ever")
            for r1 in (1.1, 1.5, 3.0)
        ),
    ],
)
def test_ratios_of_sums_that_give_no_blend_are_refused(definition: dict, ratios: list[float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ratios_to_proportions(pd.DataFrame([ratios], columns=list(definition)), definition)


@pytest.mark.parametrize(
    ("definition", "match"),
    [
        ({}, "must map each ratio's name"),
        ({"r1": ("x1", []), "r2": ("x1", "x2")}, "two different components"),
        ({"r1": ("x1", ["x1", "x2"])}, "two different components"),
        ({"r1": ("x1", ["x2", ["x3"]])}, "two different components"),
        ({"r1": ("x1", {"x2"})}, "two different components"),
        ({"r1": ("x1", "x1")}, "two different components"),
        ({"r1": ("x1", "x2", "x3")}, "two different components"),
        ({"r1": ("x1", "x2"), "r2": ("x3", "x4")}, "4 components need 3 ratios"),
        ({"r1": ("x1", "x2"), "r2": ("x2", "x1"), "r3": ("x3", "x4")}, "do not link"),
    ],
)
def test_ratios_that_do_not_fix_a_blend_are_refused(definition: dict, match: str) -> None:
    columns = {name: [1.0] for name in definition}
    with pytest.raises(ValueError, match=match):
        ratios_to_proportions(pd.DataFrame(columns or {"r": [1.0]}), definition)


@pytest.mark.parametrize(
    ("ratios", "total", "match"),
    [
        ({"r1": [0.5]}, 1.0, r"ratios has no column \['r2'\]"),
        ({"r1": [0.5], "r2": [0.0]}, 1.0, "finite number above zero"),
        ({"r1": [0.5], "r2": [np.nan]}, 1.0, "finite number above zero"),
        ({"r1": [0.5], "r2": ["high"]}, 1.0, "must hold numbers"),
        ({"r1": [0.5], "r2": [1.0]}, 0, "total must be a finite number above zero, not 0"),
        ({"r1": [0.5], "r2": [1.0]}, True, "not True"),
    ],
)
def test_ratios_that_cannot_be_converted_are_refused(ratios: dict, total: float, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ratios_to_proportions(pd.DataFrame(ratios), ENAMEL, total=total)


def test_blends_whose_ratios_cannot_be_taken_are_refused() -> None:
    with pytest.raises(ValueError, match="divides by 'x1', which is zero in some blends"):
        proportions_to_ratios(pd.DataFrame({"x1": [0.0], "x2": [0.5], "x3": [0.5]}), ENAMEL)
    with pytest.raises(ValueError, match="at least zero"):
        proportions_to_ratios(pd.DataFrame({"x1": [-0.1], "x2": [0.6], "x3": [0.5]}), ENAMEL)
    with pytest.raises(TypeError, match="must be a DataFrame, not dict"):
        proportions_to_ratios({"x1": [0.5]}, ENAMEL)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- component amounts
@pytest.mark.parametrize(
    ("drop", "expected"),
    [
        # Box and Draper (2007), Section 18.4: {3, 3} + {3, 2} + {3, 1} + {3, 0}, 20 = 10 + 6 + 3 + 1 runs
        (["x4"], {Fraction(1): 10, Fraction(2, 3): 6, Fraction(1, 3): 3, Fraction(0): 1}),
        # {2, 3} + 2 x {2, 2} + 3 x {2, 1} + 4 x {2, 0}
        (["x3", "x4"], {Fraction(1): 4, Fraction(2, 3): 6, Fraction(1, 3): 6, Fraction(0): 4}),
    ],
)
def test_the_lattice_projects_onto_the_printed_lattices_of_amounts(drop: list[str], expected: dict) -> None:
    design = lattice(4, 3)
    projected = project_mixture(design, drop=drop)
    counts = projected["runs_per_amount"]
    assert {Fraction(amount).limit_denominator(10): runs for amount, runs in counts.items()} == expected
    assert list(counts.index) == sorted(counts.index, reverse=True)
    kept = [c for c in design.columns if c not in drop]
    amounts, blends = projected["amounts"], projected["blends"]
    pd.testing.assert_frame_equal(amounts[kept], design[kept])
    np.testing.assert_allclose(amounts["total"], design[kept].sum(axis=1))
    # at each amount the blends of the kept components are a simplex lattice of a lower degree
    for amount, runs in amounts.groupby(amounts["total"].round(9)):
        if amount == 0:
            assert blends.loc[runs.index].isna().all().all()
            continue
        degree = round(3 * amount)
        found = blends.loc[runs.index].drop_duplicates().sort_values(kept).to_numpy()
        np.testing.assert_allclose(found, lattice(len(kept), degree).sort_values(kept).to_numpy())


# Box and Draper (2007), Section 18.4 and Table 18.11: dropping r of the components of the {q, m} lattice
# leaves the lattice {q - r, m - k} at A = (m - k) / m, run C(r + k - 1, k) times.
@pytest.mark.parametrize(
    ("n_components", "degree", "n_dropped"),
    [(4, 3, 1), (4, 3, 2), (5, 3, 1), (5, 3, 2), (5, 3, 3), (5, 4, 1), (5, 4, 2), (5, 4, 3)],
)
def test_each_amount_holds_the_printed_lattice_and_its_copies(n_components: int, degree: int, n_dropped: int) -> None:
    drop = [f"x{n_components - i}" for i in range(n_dropped)]
    found = project_mixture(lattice(n_components, degree), drop=drop)["lattices"]
    expected = [(n_components - n_dropped, degree - k, math.comb(n_dropped + k - 1, k)) for k in range(degree + 1)]
    assert [tuple(row) for row in found.itertuples(index=False)] == expected
    np.testing.assert_allclose(found.index, [(degree - k) / degree for k in range(degree + 1)])


def test_the_projected_simplex_centroid_holds_a_lattice_only_at_its_vertices_and_origin() -> None:
    """Box and Draper (2007), Table 18.12: the four-component centroid without x4, at five amounts."""
    centroid = pd.DataFrame(
        [
            np.isin(range(4), blend) / len(blend)
            for size in range(1, 5)
            for blend in itertools.combinations(range(4), size)
        ],
        columns=["x1", "x2", "x3", "x4"],
    )
    found = project_mixture(centroid, drop=["x4"])["lattices"]
    assert list(found.index) == pytest.approx([1, 3 / 4, 2 / 3, 1 / 2, 0])
    # The vertices, at A = 1/2, are the {3, 1} lattice; A = 1 adds the midpoints and centroid to them.
    assert found["degree"].tolist() == [pd.NA, pd.NA, pd.NA, 1, 0]
    assert found["copies"].tolist() == [pd.NA, pd.NA, pd.NA, 1, 1]
    assert (found["n_components"] == 3).all()


def test_blends_printed_to_three_decimals_are_on_their_lattice() -> None:
    """1/3 printed as 0.333: each blend's proportions are within 0.005 of its lattice's."""
    design = lattice(4, 3).round(3)
    expected = project_mixture(lattice(4, 3), drop=["x3", "x4"])["lattices"].reset_index(drop=True)
    found = project_mixture(design, drop=["x3", "x4"])["lattices"].reset_index(drop=True)
    pd.testing.assert_frame_equal(found, expected)


def test_a_kept_amount_within_the_tolerance_of_zero_is_the_point_with_no_amount() -> None:
    """Kept amounts of 0 and 0.005 are both within 1% of the total of zero: two copies of {2, 0}."""
    design = pd.DataFrame({"a": [1.0, 0.0, 0.0, 0.005], "b": [0.0, 1.0, 0.0, 0.0], "c": [0.0, 0.0, 1.0, 0.995]})
    found = project_mixture(design, drop=["c"])["lattices"]
    assert [tuple(row) for row in found.itertuples(index=False)] == [(2, 1, 1), (2, 0, 2)]


def test_an_amount_with_runs_on_both_sides_of_the_tolerance_of_zero_is_not_a_lattice() -> None:
    """Kept amounts of 0.012 and 0.004 are one amount, but only the second is within 1% of the total of zero."""
    design = pd.DataFrame({"a": [1.0, 0.0, 0.012, 0.004], "b": [0.0, 1.0, 0.0, 0.0], "c": [0.0, 0.0, 0.988, 0.996]})
    found = project_mixture(design, drop=["c"])["lattices"]
    assert found["degree"].tolist() == [1, pd.NA]


def test_integer_percentages_and_noise_for_zero_keep_their_lattices() -> None:
    """Whole percentages put 34/33/33 for thirds; a solver's output has 1e-8 for zero. Both pass the sum's check."""
    expected = project_mixture(lattice(4, 3), drop=["x3", "x4"])["lattices"].reset_index(drop=True)
    rounded = (100 * lattice(4, 3).to_numpy()).round()
    rounded[np.arange(len(rounded)), rounded.argmax(axis=1)] += 100 - rounded.sum(axis=1)  # 34/33/33 for thirds
    percent = pd.DataFrame(rounded, columns=lattice(4, 3).columns)
    noisy = lattice(4, 3).where(lattice(4, 3) > 0, 5e-8)
    noisy = noisy.div(noisy.sum(axis=1), axis=0)
    for design, total in ((percent, 100), (noisy, 1)):
        found = project_mixture(design, drop=["x3", "x4"], total=total)["lattices"].reset_index(drop=True)
        pd.testing.assert_frame_equal(found, expected)


def test_blends_run_unequally_often_are_not_a_lattice() -> None:
    """Three runs of one vertex and one of the other fill {2, 1}, but not in equal copies."""
    design = pd.DataFrame({"a": [1.0, 1.0, 1.0, 0.0], "b": [0.0, 0.0, 0.0, 1.0], "c": 0.0})
    assert project_mixture(design, drop=["c"])["lattices"]["degree"].tolist() == [pd.NA]


def test_blends_spread_too_finely_for_the_tolerance_are_not_a_lattice() -> None:
    """151 two-component blends, none a vertex: the lattice of degree 150 is finer than the tolerance can tell."""
    x = (np.arange(151) + 0.5) / 151
    found = project_mixture(pd.DataFrame({"a": x, "b": 1 - x, "c": 0.0}), drop=["c"])["lattices"]
    assert found["degree"].tolist() == [pd.NA]


def test_many_runs_at_one_amount_are_labelled_quickly() -> None:
    """The degrees tried stop where the tolerance can no longer tell the lattice's points apart."""
    blends = np.random.default_rng(1).dirichlet([1, 1], size=20_000)
    design = pd.DataFrame({"a": blends[:, 0], "b": blends[:, 1], "c": 0.0})
    started = time.perf_counter()
    found = project_mixture(design, drop=["c"])["lattices"]
    assert time.perf_counter() - started < 2
    assert found["degree"].tolist() == [pd.NA]


def test_one_kept_component_has_its_runs_as_copies_and_no_degree() -> None:
    """A lattice of one component is the same one blend at every degree, as Box and Draper's {1, m} is."""
    found = project_mixture(lattice(4, 3), drop=["x2", "x3", "x4"])["lattices"]
    assert found["degree"].tolist() == [pd.NA, pd.NA, pd.NA, 0]
    assert found["copies"].tolist() == [1, 3, 6, 10]
    assert (found["n_components"] == 1).all()


def test_a_projection_in_percentages() -> None:
    design = 100 * lattice(3, 2)
    projected = project_mixture(design, drop=["x3"], total=100)
    assert projected["runs_per_amount"].to_dict() == {100.0: 3, 50.0: 2, 0.0: 1}
    np.testing.assert_allclose(projected["blends"].dropna().sum(axis=1), 100)


@pytest.mark.parametrize(
    ("design", "drop", "match"),
    [
        (lattice(3, 2), ["x9"], "drop must name some of the components"),
        (lattice(3, 2), [], "drop must name some of the components"),
        (lattice(3, 2), ["x1", "x2", "x3"], "keep at least one"),
        (lattice(3, 2) * 2, ["x3"], "must add up to the total, 1.0: the blend in row 0 adds up to 2"),
        (lattice(3, 2).rename(columns={"x1": "total"}), ["x3"], "kept component is named 'total'"),
        (pd.concat([lattice(3, 2), lattice(3, 2)["x1"]], axis=1), ["x3"], r"more than one column named \['x1'\]"),
        (lattice(3, 2).assign(x1=lambda d: d["x1"].where(d.index > 0)), ["x3"], "at least zero"),
    ],
)
def test_a_design_that_cannot_be_projected_is_refused(design: pd.DataFrame, drop: list[str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        project_mixture(design, drop=drop)


def test_drop_is_a_list_and_design_a_data_frame() -> None:
    with pytest.raises(TypeError, match="drop must be a list"):
        project_mixture(lattice(3, 2), drop="x3")
    with pytest.raises(TypeError, match="components must be a list"):
        project_mixture(lattice(3, 2), drop=["x3"], components=3)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="design must be a DataFrame, not dict"):
        project_mixture({"x1": [1.0]}, drop=["x1"])  # type: ignore[arg-type]
    # Any list-like names the components: an Index, a tuple, an array.
    design = lattice(3, 2)
    expected = project_mixture(design, drop=["x3"])["runs_per_amount"]
    for drop in (design.columns[2:], ("x3",), np.array(["x3"])):
        pd.testing.assert_series_equal(project_mixture(design, drop=drop)["runs_per_amount"], expected)


def test_a_generated_design_names_its_components() -> None:
    """A generated design carries its RunOrder beside the components, which is not one of them."""
    design = generate_design([Factor(name=n, type="mixture", low=0, high=1) for n in "ABCD"], design_type="mixture")
    with pytest.raises(ValueError, match=r"name the components with components=\[\.\.\.\]"):
        project_mixture(design.design, drop=["D"])
    projected = project_mixture(design.design, drop=["D"], components=list("ABCD"))
    assert list(projected["amounts"].columns) == ["A", "B", "C", "total"]
    assert projected["runs_per_amount"].sum() == len(design.design)


def test_blends_printed_to_a_few_decimals_project_as_their_exact_lattice() -> None:
    """Proportions printed to three decimals (1/3 as 0.333) add up to 0.999, as analysis accepts them."""
    for design, total in ((lattice(4, 3).round(3), 1), ((100 * lattice(4, 3)).round(1), np.int64(100))):
        counts = project_mixture(design, drop=["x4"], total=total)["runs_per_amount"]
        found = {Fraction(amount / float(total)).limit_denominator(10): runs for amount, runs in counts.items()}
        assert found == {Fraction(1): 10, Fraction(2, 3): 6, Fraction(1, 3): 3, Fraction(0): 1}


def test_close_amounts_are_one_amount_only_within_the_tolerance_of_the_largest() -> None:
    """Amounts 0.004 apart do not chain into one: each group spans 1% of the total at most."""
    design = pd.DataFrame({"a": [1.0, 0.996, 0.992, 0.988], "b": [0.0, 0.004, 0.008, 0.012]})
    assert project_mixture(design, drop=["b"])["runs_per_amount"].to_dict() == {0.996: 3, 0.988: 1}


def test_ratios_far_from_one_do_not_overflow() -> None:
    definition = {"a": ("x1", "x2"), "b": ("x2", "x3"), "c": ("x3", "x4")}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        blends = ratios_to_proportions(pd.DataFrame({"a": [1e-110], "b": [1e-110], "c": [1e-110]}), definition)
    # x4 = 1, x3 = 1e-110, x2 = 1e-220; x1 = 1e-330 is below the smallest float, so 0.
    np.testing.assert_allclose(blends.to_numpy(), [[0.0, 1e-220, 1e-110, 1.0]], rtol=1e-9)
    assert ratios_to_proportions(pd.DataFrame({"a": [], "b": [], "c": []}), definition).shape == (0, 4)


def test_the_examples_in_the_docstrings_print_what_they_show() -> None:
    result = doctest.testmod(importlib.import_module("process_improve.experiments.mixture_conversions"), report=False)
    assert result.attempted > 0
    assert result.failed == 0
