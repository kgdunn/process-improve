"""Tests for mixture blends in ratio variables and in component amounts (#973 M5, M6)."""

from __future__ import annotations

import itertools
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import project_mixture, proportions_to_ratios, ratios_to_proportions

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


@pytest.mark.parametrize(
    ("definition", "match"),
    [
        ({}, "must map each ratio's name"),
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
        (lattice(3, 2) * 2, ["x3"], "must add up to the total, 1.0"),
        (lattice(3, 2).assign(x1=lambda d: d["x1"].where(d.index > 0)), ["x3"], "at least zero"),
    ],
)
def test_a_design_that_cannot_be_projected_is_refused(design: pd.DataFrame, drop: list[str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        project_mixture(design, drop=drop)


def test_drop_is_a_list() -> None:
    with pytest.raises(TypeError, match="drop must be a list"):
        project_mixture(lattice(3, 2), drop="x3")  # type: ignore[arg-type]
