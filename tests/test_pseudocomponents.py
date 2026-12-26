"""Pseudocomponents of a mixture with lower bounds (#788 A10) or upper bounds (#973 M4) on its components.

The pid-book's mixture section puts lower bounds of 0.2, 0.2 and 0 on three ingredients, so the
pure first pseudocomponent is the blend (0.8, 0.2, 0.0). Goos and Jones's rolling mill bounds each
of three mills by 0.1, and the reference catalog codes its runs in pseudocomponents itself.
These tests hold the conversions to both, and to the geometry of the region.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import from_pseudocomponents, project_mixture, to_pseudocomponents, u_simplex_check
from process_improve.experiments.reference_catalogue import reference_experiments


def test_the_pure_first_pseudocomponent_of_the_pid_book_s_region():
    """Lower bounds 0.2, 0.2 and 0, which add to 0.4: x_1 = 100% is a_1 = 0.8, a_2 = 0.2, a_3 = 0.0."""
    blend = from_pseudocomponents([1.0, 0.0, 0.0], [0.2, 0.2, 0.0])
    assert blend == pytest.approx([0.8, 0.2, 0.0])


def test_the_region_s_vertices_are_the_pure_pseudocomponents():
    """Each vertex of the bounded region has one component at 1 - (the others' bounds), the rest at theirs."""
    lower = np.array([0.1, 0.25, 0.05])
    vertices = np.array([[1 - 0.30, 0.25, 0.05], [0.1, 1 - 0.15, 0.05], [0.1, 0.25, 1 - 0.35]])
    assert to_pseudocomponents(vertices, lower) == pytest.approx(np.eye(3))


def test_the_rolling_mill_runs_are_coded_as_the_catalogue_codes_them():
    """Mills bounded by 0.1 each: (0.1, 0.8, 0.1) is pure mill 2, (0.1, 0.45, 0.45) the 50:50 blend of 2 and 3."""
    [entry] = [e for e in reference_experiments(source="goos-jones-2011") if e["name"] == "goos-jones-rolling-mill"]
    runs = pd.DataFrame(entry["runs"]["rows"], columns=entry["runs"]["columns"])
    mills = runs[["mill1", "mill2", "mill3"]]
    bounds = {f["name"]: f["low"] for f in entry["factors"] if f.get("coding") == "pseudocomponent"}
    coded = to_pseudocomponents(mills, bounds)
    assert list(coded.columns) == ["mill1", "mill2", "mill3"]
    assert coded.index.equals(mills.index)
    assert coded.to_numpy() == pytest.approx((mills.to_numpy() - 0.1) / 0.7)
    assert coded.iloc[0].tolist() == pytest.approx([0.0, 1.0, 0.0])
    assert coded.iloc[2].tolist() == pytest.approx([0.0, 0.5, 0.5])
    assert coded.sum(axis=1).to_numpy() == pytest.approx(1.0)


def test_the_conversions_undo_each_other_and_keep_the_total():
    rng = np.random.default_rng(4)
    lower = np.array([0.15, 0.05, 0.3, 0.0])
    pseudo = rng.dirichlet(np.ones(4), size=50)
    blends = from_pseudocomponents(pseudo, lower)
    assert blends.sum(axis=1) == pytest.approx(1.0)
    assert np.all(blends >= lower - 1e-15)
    assert to_pseudocomponents(blends, lower) == pytest.approx(pseudo)


def test_percentages_use_the_total_100():
    assert from_pseudocomponents([0.5, 0.5, 0.0], [20.0, 20.0, 0.0], total=100.0) == pytest.approx([50.0, 50.0, 0.0])


def test_a_component_a_mapping_does_not_name_has_the_bound_0():
    blends = pd.DataFrame({"a": [0.5], "b": [0.3], "c": [0.2]})
    coded = to_pseudocomponents(blends, {"a": 0.2, "b": 0.2})
    assert coded.iloc[0].tolist() == pytest.approx([0.5, 1 / 6, 1 / 3])


@pytest.mark.parametrize(
    ("blends", "lower", "message"),
    [
        ([0.5, 0.5], [0.6, 0.5], "leaves no room"),
        ([0.5, 0.5], [-0.1, 0.0], "0 or more"),
        ([0.5, 0.5], [0.1], "one bound per component, 2"),
        ([0.5, np.nan], [0.1, 0.1], "finite numbers"),
        (pd.DataFrame({"a": [0.5], "b": [0.5]}), {"z": 0.1}, "not columns of the blends"),
    ],
)
def test_bounds_that_cannot_be_used_are_refused(blends, lower, message):
    with pytest.raises(ValueError, match=message):
        to_pseudocomponents(blends, lower)


def test_bounds_by_name_need_a_data_frame():
    with pytest.raises(TypeError, match="need the blends as a DataFrame"):
        to_pseudocomponents([0.5, 0.5], {"a": 0.1})


FIGURE_17_4A = [0.50, 0.45, 0.40]  # Box and Draper's upper bounds whose U-simplex lies inside the mixture simplex


def test_the_u_simplex_vertices_are_the_pure_u_pseudocomponents():
    """Eq. (17.3.1): each vertex puts two components at their upper bounds, (0.15, 0.45, 0.40) and so on."""
    vertices = from_pseudocomponents(np.eye(3), upper=FIGURE_17_4A)
    assert vertices == pytest.approx(np.array([[0.15, 0.45, 0.40], [0.50, 0.10, 0.40], [0.50, 0.45, 0.05]]))
    assert vertices.sum(axis=1) == pytest.approx(1.0)


def test_u_pseudocomponents_go_and_come_back_and_add_to_one():
    blends = pd.DataFrame({"a": [0.3, 0.4], "b": [0.35, 0.3], "c": [0.35, 0.3]}, index=[7, 9])
    coded = to_pseudocomponents(blends, upper={"a": 0.50, "b": 0.45, "c": 0.40})
    assert coded.index.equals(blends.index)
    assert coded.sum(axis=1).to_numpy() == pytest.approx(1.0)
    assert coded.loc[7, "a"] == pytest.approx((0.50 - 0.3) / 0.35)
    assert from_pseudocomponents(coded, upper={"a": 0.50, "b": 0.45, "c": 0.40}).to_numpy() == pytest.approx(blends)


def test_an_unnamed_component_has_no_upper_bound():
    """A component the mapping leaves out is bounded by the total, as if it had no upper bound."""
    blends = pd.DataFrame({"a": [0.2], "b": [0.8]})
    coded = to_pseudocomponents(blends, upper={"a": 0.5})
    assert coded.to_numpy() == pytest.approx(np.array([[(0.5 - 0.2) / 0.5, (1.0 - 0.8) / 0.5]]))


@pytest.mark.parametrize(
    ("upper", "upper_sum", "less_smallest", "inside"),
    [(FIGURE_17_4A, 1.35, 0.95, True), ([0.55, 0.50, 0.52], 1.57, 1.07, False), ([0.5, 0.5, 0.5], 1.5, 1.0, True)],
)
def test_the_u_simplex_check_of_box_and_drapers_figure_17_4(upper, upper_sum, less_smallest, inside):
    """Eq. (17.3.2): inside when U - U_min <= 1; the third set touches every face of the simplex."""
    check = u_simplex_check(upper)
    assert check["upper_sum"] == pytest.approx(upper_sum)
    assert check["upper_sum_less_smallest"] == pytest.approx(less_smallest)
    assert check["inside"] is inside


def test_the_u_simplex_check_agrees_with_its_vertices():
    """Outside the simplex means a vertex of the U-simplex has a negative proportion."""
    for upper in (FIGURE_17_4A, [0.55, 0.50, 0.52], [0.9, 0.3, 0.2]):
        vertices = from_pseudocomponents(np.eye(3), upper=upper)
        assert u_simplex_check(upper)["inside"] == bool(np.all(vertices >= -1e-12))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"lower": [0.1, 0.1, 0.1], "upper": FIGURE_17_4A}, "not both and not neither"),
        ({}, "not both and not neither"),
        ({"upper": [0.3, 0.3, 0.3]}, "is not above a total"),
        ({"upper": [0.5, -0.1, 0.9]}, "finite number, 0 or more"),
    ],
)
def test_bad_bounds_are_refused(options, message):
    with pytest.raises(ValueError, match=message):
        to_pseudocomponents([0.3, 0.3, 0.4], **options)


@pytest.mark.parametrize("bound", ["lower", "upper"])
@pytest.mark.parametrize("total", [1.0, 100.0])
def test_a_blend_that_does_not_add_up_to_the_total_is_refused_by_its_row(bound: str, total: float) -> None:
    """0.5, 0.3 and 0.3 of a total of 1: a slip that gave pseudocomponents adding to 1.17, or 0.83."""
    limits = {bound: np.array([0.2, 0.2, 0.0] if bound == "lower" else [0.6, 0.5, 0.4]) * total}
    blends = np.array([[0.5, 0.3, 0.2], [0.5, 0.3, 0.3]]) * total
    with pytest.raises(ValueError, match=rf"must add up to the total, {total:g}: .* row 1 adds up to {1.1 * total:g}"):
        to_pseudocomponents(blends, total=total, **limits)
    with pytest.raises(ValueError, match=r"row 'second' adds up to"):
        to_pseudocomponents(pd.DataFrame(blends, index=["first", "second"]), total=total, **limits)
    with pytest.raises(ValueError, match=r"row 0 adds up to"):
        to_pseudocomponents(blends[1], total=total, **limits)


def test_a_row_is_named_as_a_plain_number() -> None:
    blends = pd.DataFrame([[0.5, 0.5], [0.5, 0.6]], index=[1, 2])
    with pytest.raises(ValueError, match=r"row 2 adds up to 1\.1\."):
        to_pseudocomponents(blends, [0.1, 0.1])


def test_pseudocomponents_add_up_to_1_whatever_the_total() -> None:
    """In percent a pseudocomponent is still a fraction: 100% of the first is 1, not 100."""
    assert from_pseudocomponents([1.0, 0.0, 0.0], [20, 20, 0], total=100) == pytest.approx([80, 20, 0])
    with pytest.raises(ValueError, match=r"must add up to 1, whatever the total of the blend: .* adds up to 100"):
        from_pseudocomponents([100.0, 0.0, 0.0], [20, 20, 0], total=100)


def test_proportions_printed_to_three_decimals_are_blends() -> None:
    printed = [[0.333, 0.333, 0.333], [0.667, 0.167, 0.167]]
    assert to_pseudocomponents(printed, [0.1, 0.1, 0.0]) == pytest.approx((np.array(printed) - [0.1, 0.1, 0]) / 0.8)


@pytest.mark.parametrize("span", [0.05, 0.1, 0.3])
@pytest.mark.parametrize("total", [1.0, 100.0])
@pytest.mark.parametrize("side", ["lower", "upper"])
def test_what_one_conversion_returns_the_other_takes_back(span: float, total: float, side: str) -> None:
    """Blends printed to two decimals: a sum 1% off is ``1 / span`` times further off in pseudocomponents."""
    rng = np.random.default_rng(0)
    room = rng.dirichlet(np.ones(3), size=500) * span
    if side == "lower":
        bounds = np.array([0.4, 0.3, 0.3 - span])
        printed = ((bounds + room).round(2)) * total
    else:
        bounds = np.array([0.4, 0.4, 0.2 + span])
        printed = ((bounds - room).round(2)) * total
    limits = {side: bounds * total}
    assert np.ptp(printed.sum(axis=1)) > 0.015 * total  # some of the sums are off, by the printing
    coded = to_pseudocomponents(printed, total=total, **limits)
    assert from_pseudocomponents(coded, total=total, **limits) == pytest.approx(printed)


def test_thirds_printed_to_two_decimals_are_blends() -> None:
    """0.33 three times is 0.99: within 1% of 1 as written, and past it by the last bit of a float."""
    thirds = [0.33, 0.33, 0.33]
    assert abs(sum(thirds) - 1.0) > 0.01  # the last bit
    coded = to_pseudocomponents(thirds, [0.2, 0.2, 0.0])
    assert coded == pytest.approx((np.array(thirds) - [0.2, 0.2, 0.0]) / 0.6)
    assert from_pseudocomponents(thirds, [0.0, 0.0, 0.0]) == pytest.approx(thirds)
    assert to_pseudocomponents([0.34, 0.34, 0.33], [0.2, 0.2, 0.0]).sum() == pytest.approx(1 + 0.01 / 0.6)
    projected = project_mixture(pd.DataFrame([thirds, [0.5, 0.25, 0.25]], columns=["a", "b", "c"]), ["c"])
    assert projected["amounts"]["total"].tolist() == pytest.approx([0.66, 0.75])


@pytest.mark.parametrize(("coded", "message"), [([0.6, 0.3, 0.3], "adds up to 1.2"), ([0.3, 0.3, 0.2], "to 0.8")])
def test_pseudocomponents_of_a_blend_more_than_1_percent_off_are_refused(coded: list[float], message: str) -> None:
    """Lower bounds that leave 0.1: pseudocomponents adding to 1.2 are a blend adding to 1.02."""
    lower = [0.4, 0.3, 0.2]
    assert from_pseudocomponents([0.5, 0.3, 0.29], lower).sum() == pytest.approx(1.009)
    with pytest.raises(ValueError, match=message):
        from_pseudocomponents(coded, lower)
    with pytest.raises(ValueError, match=r"adds up to 1\.0101"):
        to_pseudocomponents([0.5, 0.3, 0.2101], lower)
