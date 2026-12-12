"""Tests for mixture designs in orthogonal blocks (Box and Draper 2007, section 18.5)."""

import doctest
import itertools
import warnings

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import designs_mixture_blocks
from process_improve.experiments.designs_mixture_blocks import blocks_orthogonal, orthogonal_mixture_blocks


def _three_ingredient_determinant(a: float, b: float, c: float, u: float, v: float, w: float) -> float:
    """Box and Draper's Eq. 18.5.2, |X'X| of Table 18.13."""
    return 96 * (a - b) ** 4 * (b - c) ** 4 * (c - a) ** 4 * ((a * b + b * c + c * a) - (u * v + u * w + v * w)) ** 2


class TestThreeComponents:
    def test_the_search_finds_the_books_optimum(self) -> None:
        """|X'X| is largest, 2.66872e-4, at a = 0, b = 0.16850, c = 0.83150 (p. 580)."""
        found = orthogonal_mixture_blocks(3)
        np.testing.assert_allclose(found["levels"], [0.0, 0.16850, 0.83150], atol=5e-5)
        assert found["determinant"] == pytest.approx(2.668721e-4, rel=1e-6)
        np.testing.assert_allclose(found["common_run"], [1 / 3] * 3)

    def test_the_runs_are_table_18_13(self) -> None:
        found = orthogonal_mixture_blocks(3, levels=[0.1, 0.2, 0.7], common_run=[0.2, 0.3, 0.5])
        a, b, c = 0.1, 0.2, 0.7
        expected = [[a, b, c], [b, c, a], [c, a, b], [0.2, 0.3, 0.5], [a, c, b], [b, a, c], [c, b, a], [0.2, 0.3, 0.5]]
        np.testing.assert_allclose(found["design"][["x1", "x2", "x3"]].to_numpy(), expected)
        assert found["design"]["Block"].tolist() == [1, 1, 1, 1, 2, 2, 2, 2]

    @pytest.mark.parametrize(
        ("levels", "common_run"),
        [
            ((0.0, 0.168, 0.832), (1 / 3, 1 / 3, 1 / 3)),
            ((0.1, 0.2, 0.7), (0.2, 0.3, 0.5)),
            ((0.3, 0.0, 0.7), (1, 0, 0)),
        ],
    )
    def test_the_determinant_is_eq_18_5_2(self, levels: tuple, common_run: tuple) -> None:
        found = orthogonal_mixture_blocks(3, levels=levels, common_run=common_run)
        assert found["determinant"] == pytest.approx(_three_ingredient_determinant(*levels, *common_run), rel=1e-9)

    def test_the_printed_levels_give_the_catalogued_determinant(self) -> None:
        """At the printed b = 0.168, |X'X| is 2.668660e-4, just below the maximum."""
        found = orthogonal_mixture_blocks(3, levels=[0, 0.168, 0.832])
        assert found["determinant"] == pytest.approx(2.668660e-4, rel=1e-6)


class TestFourComponents:
    def test_the_search_finds_the_books_optimum(self) -> None:
        """The best (a, b, c, d) is (0, 0, 0.240, 0.760), from Box and Draper's grid (p. 583)."""
        found = orthogonal_mixture_blocks(4)
        np.testing.assert_allclose(found["levels"], [0.0, 0.0, 0.24012, 0.75988], atol=5e-5)
        assert found["determinant"] == pytest.approx(1.2397576e-6, rel=1e-6)
        assert found["design"].groupby("Block").size().tolist() == [9, 9]
        assert blocks_orthogonal(found["design"], "Block")

    def test_the_rounded_levels(self) -> None:
        """|X'X| = 1.23975522e-6 at 0.24 and 0.76, and 1.22346140e-6 at 1/4 and 3/4 (Design A1)."""
        assert orthogonal_mixture_blocks(4, levels=[0, 0, 0.24, 0.76])["determinant"] == pytest.approx(
            1.23975522e-6, rel=1e-8
        )
        assert orthogonal_mixture_blocks(4, levels=[0, 0, 0.25, 0.75])["determinant"] == pytest.approx(
            1.22346140e-6, rel=1e-8
        )

    def test_four_of_the_twelve_orderings_fit_the_model(self) -> None:
        """Of the twelve orderings of (0, 0, 0.24, 0.76), four are optimal and eight singular."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            found = [
                orthogonal_mixture_blocks(4, levels=levels)["determinant"]
                for levels in sorted(set(itertools.permutations((0, 0, 0.24, 0.76))))
            ]
        assert sum(value == pytest.approx(1.23975522e-6, rel=1e-8) for value in found) == 4
        assert found.count(0.0) == 8
        assert len(caught) == 8
        assert "no unique fit" in str(caught[0].message)

    def test_two_runs_repeat_in_both_blocks(self) -> None:
        """The runs dcba and cdab are in both blocks (Table 18.16)."""
        levels = [0.05, 0.15, 0.3, 0.5]
        design = orthogonal_mixture_blocks(4, levels=levels)["design"]
        for order in ("dcba", "cdab"):
            run = [levels["abcd".index(letter)] for letter in order]
            here = np.isclose(design[["x1", "x2", "x3", "x4"]].to_numpy(), run).all(axis=1)
            assert design.loc[here, "Block"].tolist() == [1, 2]


@pytest.mark.parametrize("n_components", [3, 4])
def test_the_centroid_is_the_best_common_run(n_components: int) -> None:
    best = orthogonal_mixture_blocks(n_components)
    centroid = np.full(n_components, 1 / n_components)
    for i, j in itertools.permutations(range(n_components), 2):
        moved = centroid.copy()
        moved[i] += 0.02
        moved[j] -= 0.02
        found = orthogonal_mixture_blocks(n_components, levels=best["levels"], common_run=moved)
        assert found["determinant"] < best["determinant"]


def test_a_pure_component_can_beat_the_centroid() -> None:
    """For four components the default common run is Box and Draper's centroid, not the best one."""
    vertex = orthogonal_mixture_blocks(4, common_run=[1, 0, 0, 0])
    assert vertex["determinant"] == pytest.approx(1.358954e-6, rel=1e-5)
    assert vertex["determinant"] > orthogonal_mixture_blocks(4)["determinant"]


def test_the_warning_names_the_levels_and_the_common_run() -> None:
    with pytest.warns(UserWarning, match=r"levels \[0\.0, 0\.5, 0\.5\] and the common run"):
        orthogonal_mixture_blocks(3, levels=[0, 0.5, 0.5])


@pytest.mark.parametrize("levels", [[0.8, 0.2, 1 - 0.8 - 0.2], np.array([0.1, 0.2, 0.7], dtype=np.float32)])
def test_levels_that_add_to_1_in_floating_point(levels: list) -> None:
    found = orthogonal_mixture_blocks(3, levels=levels)
    assert found["levels"].min() >= 0
    assert found["levels"].sum() == pytest.approx(1, abs=1e-15)


def test_a_numpy_integer_number_of_components() -> None:
    assert len(orthogonal_mixture_blocks(np.int64(3))["design"]) == 8


def test_the_examples_run() -> None:
    finder = doctest.DocTestFinder()
    runner = doctest.DocTestRunner()
    for test in finder.find(designs_mixture_blocks, globs=vars(designs_mixture_blocks)):
        runner.run(test)
    assert runner.failures == 0
    assert runner.tries > 0


def test_named_components() -> None:
    design = orthogonal_mixture_blocks(3, components=["flour", "water", "yeast"])["design"]
    assert design.columns.tolist() == ["flour", "water", "yeast", "Block"]


def test_the_search_for_the_common_run_finds_a_pure_component_for_four_components() -> None:
    """With the levels searched again, a pure component as the common run gives |X'X| about 10% larger."""
    found = orthogonal_mixture_blocks(4, common_run="search")
    np.testing.assert_allclose(found["common_run"], [1, 0, 0, 0])
    np.testing.assert_allclose(found["levels"], [0, 0, (5 - 5**0.5) / 10, (5 + 5**0.5) / 10], atol=5e-5)
    assert found["determinant"] == pytest.approx(1.358954e-6, rel=1e-5)
    assert blocks_orthogonal(found["design"], "Block")


def test_the_search_keeps_the_centroid_for_three_components() -> None:
    searched = orthogonal_mixture_blocks(3, common_run="search")
    np.testing.assert_allclose(searched["common_run"], [1 / 3] * 3)
    assert searched["determinant"] == pytest.approx(orthogonal_mixture_blocks(3)["determinant"], rel=1e-9)


@pytest.mark.filterwarnings("ignore:The levels .* leave the Scheffé quadratic model with no unique fit")
@pytest.mark.parametrize("levels", [[0.0, 0.168, 0.832], [0.1, 0.2, 0.7]])
def test_no_common_run_of_a_grid_beats_the_one_searched_for_given_levels(levels: list) -> None:
    found = orthogonal_mixture_blocks(3, levels=levels, common_run="search")
    np.testing.assert_allclose(found["levels"], levels)
    grid = [np.array([i, j, 10 - i - j]) / 10 for i in range(11) for j in range(11 - i)]
    best = max(orthogonal_mixture_blocks(3, levels=levels, common_run=run)["determinant"] for run in grid)
    assert found["determinant"] >= best * (1 - 1e-9)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_a_search_with_levels_that_fit_with_no_common_run_warns_once() -> None:
    """No common run fits the model with two equal levels: the search stops at the grid, with no advice to move it."""
    with pytest.warns(UserWarning, match=r"Leave levels out to search for the best ones\.$"):
        found = orthogonal_mixture_blocks(3, levels=[0, 0.5, 0.5], common_run="search")
    assert found["determinant"] == 0.0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_components": 3, "common_run": "best"}, "common_run must be 3 proportions adding to 1, 'search' or None"),
        ({"n_components": 2}, "3 or 4 components"),
        ({"n_components": 5}, "3 or 4 components"),
        ({"n_components": True}, "3 or 4 components"),
        ({"n_components": 3.0}, "3 or 4 components"),
        ({"n_components": np.array(3)}, "3 or 4 components"),
        ({"n_components": 3, "levels": [0.5, 0.5]}, "3 finite numbers"),
        ({"n_components": 3, "levels": [-0.1, 0.5, 0.6]}, "none below 0"),
        ({"n_components": 3, "levels": [np.nan, 0.5, 0.5]}, "finite numbers"),
        ({"n_components": 3, "levels": [0.2, 0.2, 0.2]}, "add to 1"),
        ({"n_components": 3, "levels": "abc"}, "must be 3 numbers"),
        ({"n_components": 3, "levels": [0.5, "0.5", 0]}, "must be 3 numbers"),
        ({"n_components": 3, "levels": [True, 0, 0]}, "must be 3 numbers"),
        ({"n_components": 3, "common_run": [0.5, 0.6, 0]}, "common_run must add to 1"),
        ({"n_components": 3, "components": ["a", "b"]}, "3 distinct names"),
        ({"n_components": 3, "components": ["a", "a", "b"]}, "3 distinct names"),
        ({"n_components": 3, "components": ["a", "b", "Block"]}, "none of them RunOrder, Block, WholePlot"),
        ({"n_components": 3, "components": ["a", "b", "RunOrder"]}, "none of them RunOrder"),
        ({"n_components": 3, "components": "abc"}, "3 distinct names"),
        ({"n_components": 3, "components": ["a", "b", 3]}, "3 distinct names"),
    ],
)
def test_refusals(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        orthogonal_mixture_blocks(**kwargs)


def test_a_common_run_written_to_five_decimals_is_the_blend_it_rounds() -> None:
    """0.33333 three times sums to 0.99999: the centroid to its rounding (#1742), while 0.3333 is refused."""
    design = orthogonal_mixture_blocks(3, common_run=[0.33333] * 3)
    np.testing.assert_allclose(design["common_run"], [1 / 3] * 3, rtol=0, atol=1e-15)
    with pytest.raises(ValueError, match=r"they add to 0\.9999\.$"):
        orthogonal_mixture_blocks(3, common_run=[0.3333] * 3)


class TestBlocksOrthogonal:
    def test_a_quadratic_needs_equal_products_as_well(self) -> None:
        """The pure blends and three centroids have equal means of x_i, not of x_i x_j."""
        design = pd.DataFrame(
            {
                "x1": [1, 0, 0, 1 / 3, 1 / 3, 1 / 3],
                "x2": [0, 1, 0, 1 / 3, 1 / 3, 1 / 3],
                "x3": [0, 0, 1, 1 / 3, 1 / 3, 1 / 3],
                "block": ["pure", "pure", "pure", "centroid", "centroid", "centroid"],
            }
        )
        assert blocks_orthogonal(design, "block", model="scheffe_linear")
        assert not blocks_orthogonal(design, "block")

    def test_blocks_of_different_sizes(self) -> None:
        """A block of the two squares' common run alone holds the design's means only by chance."""
        found = orthogonal_mixture_blocks(3, levels=[0.1, 0.2, 0.7])["design"]
        twice = pd.concat([found, found.assign(Block=3).iloc[[0, 1, 2]]], ignore_index=True)
        assert not blocks_orthogonal(twice, "Block")
        assert blocks_orthogonal(pd.concat([found, found.assign(Block=found["Block"] + 2)]), "Block")

    def test_the_book_table_as_printed(self) -> None:
        """Table 18.13 prints the levels to three places, so its runs add to 0.999 or 1."""
        rows = [(0, 0.168, 0.832), (0.168, 0.832, 0), (0.832, 0, 0.168)]
        mates = [(0, 0.832, 0.168), (0.168, 0, 0.832), (0.832, 0.168, 0)]
        centroid = (0.333, 0.333, 0.333)
        design = pd.DataFrame([*rows, centroid, *mates, centroid], columns=["x1", "x2", "x3"])
        design["Block"] = [1] * 4 + [2] * 4
        assert blocks_orthogonal(design, "Block")
        design.loc[0, "x1"] = 0.02
        with pytest.raises(ValueError, match="add to one total"):
            blocks_orthogonal(design, "Block")

    def test_a_small_total(self) -> None:
        """The tolerance is relative to the terms, so components scaled to 1e-4 are judged alike."""
        design = pd.DataFrame(
            {
                "x1": [1, 0, 0, 1 / 3, 1 / 3, 1 / 3],
                "x2": [0, 1, 0, 1 / 3, 1 / 3, 1 / 3],
                "x3": [0, 0, 1, 1 / 3, 1 / 3, 1 / 3],
                "block": [("pure", 1)] * 3 + [("centroid", 2)] * 3,
            }
        )
        small = design.assign(x1=design["x1"] * 1e-4, x2=design["x2"] * 1e-4, x3=design["x3"] * 1e-4)
        assert blocks_orthogonal(small, "block", model="scheffe_linear")
        assert not blocks_orthogonal(small, "block")

    def test_a_looser_tolerance(self) -> None:
        found = orthogonal_mixture_blocks(3)["design"]
        found.loc[0, ["x2", "x3"]] += [1e-5, -1e-5]
        assert not blocks_orthogonal(found, "Block")
        assert blocks_orthogonal(found, "Block", tol=1e-4)

    def test_the_components_named_leave_other_columns_out(self) -> None:
        found = orthogonal_mixture_blocks(3)["design"].assign(y=np.arange(8.0))
        assert blocks_orthogonal(found, "Block", ["x1", "x2", "x3"])
        with pytest.raises(ValueError, match="add to one total"):
            blocks_orthogonal(found, "Block")

    @pytest.mark.parametrize(
        ("change", "args", "message"),
        [
            (None, ("Batch",), "no column 'Batch'"),
            (None, ("Block", ["x1", "x9"]), "no column 'x9'"),
            (None, ("Block", []), "runs and components"),
            ({"Block": [1, 1, 1, np.nan, 2, 2, 2, 2]}, ("Block",), "missing label"),
            ({"x1": ["a"] * 8}, ("Block",), "finite numbers only"),
            ({"x1": [np.nan] * 8}, ("Block",), "finite numbers only"),
        ],
    )
    def test_refusals(self, change: dict | None, args: tuple, message: str) -> None:
        design = orthogonal_mixture_blocks(3)["design"]
        if change is not None:
            design = design.assign(**change)
        with pytest.raises(ValueError, match=message):
            blocks_orthogonal(design, *args)

    def test_an_empty_design(self) -> None:
        with pytest.raises(ValueError, match="runs and components"):
            blocks_orthogonal(orthogonal_mixture_blocks(3)["design"].iloc[:0], "Block")

    def test_components_as_one_string(self) -> None:
        with pytest.raises(TypeError, match="not the string"):
            blocks_orthogonal(orthogonal_mixture_blocks(3)["design"], "Block", "x1")

    def test_an_unknown_model(self) -> None:
        with pytest.raises(ValueError, match="Unknown mixture model"):
            blocks_orthogonal(orthogonal_mixture_blocks(3)["design"], "Block", model="cubic_spline")
