"""The components of interactions of three-level factors, with Yates's names (#803 H2).

Davies (Example 9-4) splits the three-factor interaction of the cotton dyestuff 3^3, run twice in
blocks of nine, into Yates's W, X, Y and Z: X = 6191 and Z = 1002 from both replicates, W = 2939
from the second replicate and Y = 664 from the first, each from the replicate in which it is not
confounded with the blocks. Montgomery (Example 9.1) names the syrup loss components the same way.
"""

from __future__ import annotations

import doctest
import itertools

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

from process_improve.experiments import three_level_components
from process_improve.experiments.reference_catalogue import reference_experiments
from process_improve.experiments.three_level_components import interaction_components


def catalogue(source: str, name: str) -> pd.DataFrame:
    [entry] = [e for e in reference_experiments(source) if e["name"] == name]
    return pd.DataFrame(entry["runs"]["rows"], columns=entry["runs"]["columns"])


@pytest.fixture(scope="module")
def dyestuff() -> pd.DataFrame:
    runs = catalogue("davies-1956", "davies-cotton-dyestuff-3-3")
    return runs.assign(replicate=runs["Group"].str[-1])


def components(table: pd.DataFrame) -> dict[str, float]:
    return dict(zip(table["yates"], table["sum_of_squares"], strict=True))


# --------------------------------------------------------------------------- the sources
@pytest.mark.dataset
def test_davies_three_factor_components_are_yates_w_x_y_z(dyestuff):
    both = components(interaction_components(dyestuff, "Yield", ["C", "V", "N"]))
    first = components(interaction_components(dyestuff[dyestuff["replicate"] == "1"], "Yield", ["C", "V", "N"]))
    second = components(interaction_components(dyestuff[dyestuff["replicate"] == "2"], "Yield", ["C", "V", "N"]))
    # X and Z from both replicates; the book's are 0.7 above, its own rounding.
    assert both["X(CVN)"] == pytest.approx(6191, abs=1)
    assert both["Z(CVN)"] == pytest.approx(1002, abs=1)
    # W and Y from the replicate in which each is not confounded with the blocks.
    assert round(second["W(CVN)"]) == 2939
    assert round(first["Y(CVN)"]) == 664
    unconfounded = both["X(CVN)"] + both["Z(CVN)"] + second["W(CVN)"] + first["Y(CVN)"]
    assert unconfounded == pytest.approx(10796, abs=2)


@pytest.mark.dataset
def test_the_confounded_component_is_constant_within_each_block(dyestuff):
    """W is confounded with the blocks of the first replicate and Y with those of the second."""
    levels = dyestuff[["C", "V", "N"]].to_numpy() + 1
    for word, replicate in (((1, 2, 2), "1"), ((1, 1, 2), "2")):
        runs = dyestuff["replicate"] == replicate
        contrast = pd.Series(levels[runs] @ np.array(word) % 3)
        assert contrast.groupby(dyestuff.loc[runs, "Group"].to_numpy()).nunique().max() == 1


@pytest.mark.dataset
def test_montgomery_s_syrup_loss_components():
    """W = 3804.11 and X = 221.78; the book's Y and Z are each other's, as the catalog records."""
    runs = catalogue("montgomery-2013", "montgomery-syrup-loss")
    table = interaction_components(runs, "y", ["nozzle", "speed", "pressure"])
    found = components(table)
    assert round(found["W(nozzle*speed*pressure)"], 2) == 3804.11
    assert round(found["X(nozzle*speed*pressure)"], 3) == 221.778
    assert round(found["Y(nozzle*speed*pressure)"], 3) == 584.111  # printed 18.77
    assert round(found["Z(nozzle*speed*pressure)"], 3) == 18.778  # printed 584.11
    assert table.loc[table["yates"] == "W(nozzle*speed*pressure)", "component"].item() == "nozzle*speed^2*pressure^2"


# --------------------------------------------------------------------------- what the components are
@pytest.mark.dataset
def test_an_interaction_s_components_add_up_to_its_sum_of_squares(dyestuff):
    """In the full factorial, run twice, the components split the ANOVA's sums of squares exactly."""
    runs = dyestuff.rename(columns={"C": "c", "V": "v", "N": "n"})  # patsy's C() would read a column named C
    table = interaction_components(runs, "Yield", ["c", "v", "n"])
    anova = anova_lm(smf.ols("Yield ~ C(c) * C(v) * C(n)", data=runs).fit(), typ=1)
    for effect, row in (("c", "C(c)"), ("vn", "C(v):C(n)"), ("cvn", "C(c):C(v):C(n)")):
        assert table.loc[table["effect"] == effect, "sum_of_squares"].sum() == pytest.approx(anova.loc[row, "sum_sq"])
    assert table["sum_of_squares"].sum() == pytest.approx(anova["sum_sq"].drop("Residual").sum())


@pytest.mark.dataset
def test_the_runs_may_come_in_any_order(dyestuff):
    """The catalog holds the dyestuff runs by treatment; shuffled, they give the same components."""
    shuffled = dyestuff.sample(frac=1, random_state=3)
    found, expected = (interaction_components(runs, "Yield", ["C", "V", "N"]) for runs in (shuffled, dyestuff))
    pd.testing.assert_frame_equal(found, expected)


def test_yates_names_follow_the_exponents():
    runs = pd.DataFrame(list(itertools.product(range(3), repeat=3)), columns=list("ABC"))
    runs["y"] = np.random.default_rng(0).normal(size=len(runs))
    table = interaction_components(runs, "y", list("ABC")).set_index("component")
    assert table["yates"].to_dict() == {
        "A": "", "B": "", "C": "",
        "AB": "J(AB)", "AB2": "I(AB)", "AC": "J(AC)", "AC2": "I(AC)", "BC": "J(BC)", "BC2": "I(BC)",
        "ABC": "Z(ABC)", "ABC2": "Y(ABC)", "AB2C": "X(ABC)", "AB2C2": "W(ABC)",
    }  # fmt: skip
    assert set(table["df"]) == {2}


def test_four_factors_have_eight_components_of_their_interaction_and_no_yates_names():
    runs = pd.DataFrame(list(itertools.product(range(3), repeat=4)), columns=list("ABCD"))
    runs["y"] = np.random.default_rng(1).normal(size=len(runs))
    table = interaction_components(runs, "y", list("ABCD"))
    assert len(table) == 4 + 6 * 2 + 4 * 4 + 8
    assert set(table.loc[table["effect"] == "ABCD", "yates"]) == {""}
    # One run at each of the 81 settings: the 40 components hold every one of its 80 degrees of freedom.
    total = ((runs["y"] - runs["y"].mean()) ** 2).sum()
    assert table["sum_of_squares"].sum() == pytest.approx(total)


def test_reversing_a_factor_s_levels_exchanges_the_i_and_j_components():
    runs = pd.DataFrame(list(itertools.product(["lo", "mid", "hi"], repeat=2)), columns=["A", "B"])
    runs["y"] = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0]
    order = pd.CategoricalDtype(["lo", "mid", "hi"], ordered=True)
    forward = components(interaction_components(runs.astype({"A": order, "B": order}), "y", ["A", "B"]))
    backward_order = pd.CategoricalDtype(["hi", "mid", "lo"], ordered=True)
    backward = components(interaction_components(runs.astype({"A": order, "B": backward_order}), "y", ["A", "B"]))
    assert (backward["I(AB)"], backward["J(AB)"]) == pytest.approx((forward["J(AB)"], forward["I(AB)"]))


def test_the_docstring_example_prints_what_it_shows():
    """Montgomery's tool life (Example 5.5): AB = 33.333 and AB^2 = 28.000, as the docstring prints."""
    result = doctest.testmod(three_level_components, report=False)
    assert result.attempted > 0
    assert result.failed == 0


# --------------------------------------------------------------------------- what is refused
NINE = pd.DataFrame(list(itertools.product(range(3), repeat=2)), columns=["A", "B"])


@pytest.mark.parametrize(
    ("kept", "said"),
    [
        ([0, 1, 2, 3, 4, 5, 6, 7], "8 runs, 8 of them different"),
        ([*range(9), 4], "10 runs, 9 of them different"),
        ([0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8], "12 runs, 9 of them different"),
        ([0, 3, 6, 1, 4, 7, 2, 5, 8, 0, 4, 8], "12 runs, 9 of them different"),
        ([0, 1, 4, 5, 6, 8], "6 runs, 6 of them different"),
    ],
    ids=["a lost run", "a run made twice", "a level of A twice", "a fraction added", "each level twice"],
)
def test_runs_that_are_not_balanced_are_refused(kept, said):
    """With y = 10 A exactly, a lost run gave B, AB and AB^2 a sum of squares of 37.5 each (EX1B-03, #1969)."""
    runs = NINE.assign(y=10.0 * NINE["A"])
    assert interaction_components(runs, "y", ["A", "B"])["sum_of_squares"].tolist() == pytest.approx([600, 0, 0, 0])
    with pytest.raises(ValueError, match=f"equally often, or of a regular fraction of it; the design has {said}"):
        interaction_components(runs.iloc[kept], "y", ["A", "B"])


@pytest.mark.dataset
def test_a_published_design_that_confounds_a_component_gives_its_published_sums_of_squares():
    """Montgomery, Example 9.2: nine runs of A and B in three blocks, by AB^2, so a 3^(3-1) in A, B and the block.

    He prints 131.56 for A, 0.22 for B and 10.89 for the blocks, and leaves AB, 2.89, as the error.
    """
    runs = catalogue("montgomery-2013", "montgomery-3-2-in-three-blocks")
    table = interaction_components(runs, "y", ["A", "B", "block"]).set_index("component")
    found = table["sum_of_squares"].round(2)
    assert (found["A"], found["B"], found["block"]) == (131.56, 0.22, 10.89)
    assert found["A*B^2"] == 10.89, "the component confounded with the blocks"
    assert found["A*B"] == 2.89
    defining = table[table["df"] == 0]
    assert len(defining) == 1
    assert defining["sum_of_squares"].isna().all()


@pytest.mark.parametrize("replicates", [1, 2])
def test_a_fraction_gives_the_sums_of_squares_of_its_analysis_of_variance(replicates):
    """Four factors in nine runs: each main effect has the sum of squares statsmodels gives it, and its aliases too."""
    runs = NINE.assign(C=(NINE["A"] + NINE["B"]) % 3, D=(NINE["A"] + 2 * NINE["B"]) % 3)
    runs = pd.concat([runs] * replicates, ignore_index=True)
    runs["y"] = np.random.default_rng(4).normal(size=len(runs))
    table = interaction_components(runs, "y", list("ABCD")).set_index("component")["sum_of_squares"]
    renamed = runs.rename(columns=str.lower)  # patsy's C() would read a column named C
    for factor in "abcd":
        others = [f for f in "abcd" if f != factor]
        full, without = (
            smf.ols("y ~ " + " + ".join(f"C({f})" for f in names), renamed).fit() for names in ("abcd", others)
        )
        assert table[factor.upper()] == pytest.approx(without.ssr - full.ssr)
    assert (table["AB"], table["AB2"]) == (pytest.approx(table["C"]), pytest.approx(table["D"]))


@pytest.mark.parametrize(
    ("data", "factors", "message"),
    [
        (pd.DataFrame({"A": [0, 1, 2], "y": [1.0, 2.0, 3.0]}), ["B"], r"missing \['B'\]"),
        (pd.DataFrame({"A": [0, 1, 2], "z": [1.0, 2.0, 3.0]}), ["A"], r"missing \['y'\]"),
        (pd.DataFrame({"A": [0, 1, 2], "y": [1.0, 2.0, 3.0]}), ["A", "A"], "distinct factors"),
        (pd.DataFrame({"A": [0, 1, 0], "y": [1.0, 2.0, 3.0]}), ["A"], "exactly three settings"),
        (pd.DataFrame({"A": [0, 1, 2], "y": [1.0, np.nan, 3.0]}), ["A"], "finite number in every run"),
        (pd.DataFrame({"A": [0, 1, 2], "y": [1.0, 2.0, 3.0]}), ["A", "y"], "'y' cannot also be a factor"),
    ],
)
def test_data_that_cannot_be_split_are_refused(data, factors, message):
    with pytest.raises(ValueError, match=message):
        interaction_components(data, "y", factors)
