"""Design evaluation of a two-level design run in blocks: an effect confounded with the blocks is not clear."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import Factor, evaluate_design, generate_design

FACTORS = [Factor(name=name, low=-1, high=1) for name in "ABCDE"]


@pytest.fixture(scope="module")
def half_fraction_in_two_blocks():
    """Return the 2^(5-1) with E = ABCD in two blocks: the block word ABC is aliased with DE."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # generate_design warns that ABC is aliased with DE
        return generate_design(FACTORS, design_type="fractional_factorial", budget=16, n_blocks=2, n_center_points=0)


@pytest.mark.parametrize("model", [None, "A + B + C + D + E + Block"])
def test_an_interaction_aliased_with_the_block_word_is_not_clear(half_fraction_in_two_blocks, model) -> None:
    """D:E is the difference between the blocks, whether or not the model names the blocks."""
    found = evaluate_design(half_fraction_in_two_blocks, model=model, metric=["clear_effects", "resolution"])
    clear = found["clear_effects"]
    assert clear["confounded_with_blocks"] == ["D:E"]
    assert "D:E" not in clear["two_factor_interactions"]
    assert len(clear["two_factor_interactions"]) == 9
    assert clear["main_effects"] == list("ABCDE")
    assert found["resolution"] == 5  # the fraction's resolution does not count the blocks


@pytest.mark.parametrize("model", [None, "A + B + C + D + E + Block"])
def test_the_alias_structure_and_the_confounding_name_the_block(half_fraction_in_two_blocks, model) -> None:
    """The chain of DE ends with the block, and no chain treats the block as a factor."""
    found = evaluate_design(half_fraction_in_two_blocks, model=model, metric=["alias_structure", "confounding"])
    with_block = [chain for chain in found["alias_structure"] if "Block" in chain]
    assert with_block == ["DE = ABC + Block"]
    lost = [entry for entry in found["confounding"] if "Block" in entry["confounded_with"]]
    assert lost == [{"effect": "DE", "confounded_with": ["ABC", "Block"]}]


def test_an_unblocked_design_reports_no_blocks() -> None:
    """Without blocks the result is as before: no ``confounded_with_blocks`` key, ten clear interactions."""
    design = generate_design(FACTORS, design_type="fractional_factorial", budget=16, n_center_points=0)
    clear = evaluate_design(design, metric="clear_effects")["clear_effects"]
    assert "confounded_with_blocks" not in clear
    assert len(clear["two_factor_interactions"]) == 10


def _two_cubed_in_four_blocks(center_runs: int = 0) -> pd.DataFrame:
    """Return a 2^3 in four blocks, AB and AC (and so BC) confounded, with center runs in every block."""
    runs = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=list("ABC"))
    runs["Block"] = (1 + (runs["A"] * runs["B"] > 0) + 2 * (runs["A"] * runs["C"] > 0)).astype(int)
    centers = pd.DataFrame(
        [{"A": 0.0, "B": 0.0, "C": 0.0, "Block": block} for block in range(1, 5) for _ in range(center_runs)]
    )
    return pd.concat([runs, centers], ignore_index=True)


@pytest.mark.parametrize("center_runs", [0, 2])
def test_a_design_given_as_runs_loses_its_confounded_interactions(center_runs: int) -> None:
    """With no generators the aliases are read from the runs; center runs do not hide a confounded word."""
    found = evaluate_design(_two_cubed_in_four_blocks(center_runs), metric=["clear_effects", "alias_structure"])
    clear = found["clear_effects"]
    assert clear["confounded_with_blocks"] == ["A:B", "A:C", "B:C"]
    assert clear["two_factor_interactions"] == []
    assert clear["main_effects"] == ["A", "B", "C"]
    assert {chain.split(" = ")[0] for chain in found["alias_structure"] if chain.endswith("Block")} == {
        "A:B",
        "A:C",
        "B:C",
    }


def test_a_full_factorial_blocked_on_its_highest_interaction_keeps_every_effect_clear() -> None:
    """ABCD confounded with two blocks costs no main effect and no two-factor interaction."""
    runs = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=4)), columns=list("ABCD"))
    runs["Block"] = np.where(runs.prod(axis=1) > 0, 1, 2)
    clear = evaluate_design(runs, metric="clear_effects")["clear_effects"]
    assert clear["confounded_with_blocks"] == []
    assert len(clear["two_factor_interactions"]) == 6


def test_two_level_factors_given_as_labels_are_judged_as_numeric_ones_are() -> None:
    """D and E as labels: D:E is still the difference between the blocks."""
    factors = [
        *FACTORS[:3],
        Factor(name="D", type="categorical", levels=["glass", "steel"]),
        Factor(name="E", type="categorical", levels=["new", "old"]),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        design = generate_design(factors, design_type="fractional_factorial", budget=16, n_blocks=2, n_center_points=0)
    found = evaluate_design(design, metric=["clear_effects", "alias_structure"])
    assert found["clear_effects"]["confounded_with_blocks"] == ["D:E"]
    assert "D:E" not in found["clear_effects"]["two_factor_interactions"]
    assert [chain for chain in found["alias_structure"] if "Block" in chain] == ["DE = ABC + Block"]


def test_a_generated_fraction_with_center_runs_keeps_its_confounded_interactions() -> None:
    """Center runs in each block do not make a confounded interaction clear."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        design = generate_design(
            FACTORS[:4], design_type="full_factorial", n_blocks=2, n_center_points=2, block_generators=["AB"]
        )
    assert (pd.DataFrame(design.design)[list("ABCD")] == 0).all(axis=1).sum() >= 2
    clear = evaluate_design(design, metric="clear_effects")["clear_effects"]
    assert clear["confounded_with_blocks"] == ["A:B"]
    assert len(clear["two_factor_interactions"]) == 5


@pytest.mark.parametrize("coding", ["orthogonal", "effect", "treatment"])
def test_a_factor_partly_confounded_with_the_blocks_is_not_clear_in_any_coding(coding: str) -> None:
    """Levels a and b in one block, c in the other: one of the factor's two contrasts is a block difference.

    No single column of the effect or the treatment coding is constant in each block, so the
    columns are judged together, by their largest canonical correlation with the blocks.
    """
    runs = pd.DataFrame([(a, g) for g in "abc" for a in (-1.0, 1.0) for _ in range(2)], columns=["A", "G"])
    runs["Block"] = np.where(runs["G"] == "c", 2, 1)
    clear = evaluate_design(runs, model="A + G", metric="clear_effects", categorical_coding=coding)["clear_effects"]
    assert clear["confounded_with_blocks"] == ["G"]
    assert clear["main_effects"] == ["A"]
    assert clear["two_factor_interactions"] == ["A:G"]


def test_a_zero_that_is_a_level_is_not_a_center_run() -> None:
    """A at -1 and 0 in one block, 0 and +1 in the other: A differs inside each block, so it is clear."""
    runs = pd.DataFrame(
        [(-1, -1, 1), (-1, 1, 1), (0, -1, 1), (0, 1, 1), (1, -1, 2), (1, 1, 2), (0, -1, 2), (0, 1, 2)],
        columns=["A", "B", "Block"],
    ).astype({"A": float, "B": float})
    clear = evaluate_design(runs, model="A + B", metric="clear_effects")["clear_effects"]
    assert clear["confounded_with_blocks"] == []
    assert clear["main_effects"] == ["A", "B"]


def test_a_design_of_labels_alone_has_no_center_runs_to_leave_out() -> None:
    """Two factors given as labels, in two blocks on their interaction: every run counts, and A:B is lost."""
    runs = pd.DataFrame([(a, b) for a in ("low", "high") for b in ("old", "new") for _ in range(2)], columns=["A", "B"])
    runs["Block"] = np.where((runs["A"] == "low") == (runs["B"] == "old"), 1, 2)
    clear = evaluate_design(runs, model="A + B", metric="clear_effects")["clear_effects"]
    assert clear["confounded_with_blocks"] == ["A:B"]
    assert clear["main_effects"] == ["A", "B"]
    assert clear["two_factor_interactions"] == []


def test_a_word_of_the_defining_relation_is_not_called_a_block_difference() -> None:
    """A half fraction with C = AB, run twice with a center run each time: ABC is +1 in every run off the center.

    Its column varies only through the center runs, so it has no effect to lose to the blocks,
    which are the two replicates and confound nothing.
    """
    half = pd.DataFrame([(a, b, a * b) for a in (-1.0, 1.0) for b in (-1.0, 1.0)], columns=list("ABC"))
    center = pd.DataFrame([{"A": 0.0, "B": 0.0, "C": 0.0}])
    runs = pd.concat([half, center, half, center], ignore_index=True).assign(Block=[1] * 5 + [2] * 5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = evaluate_design(runs, model="A + B + C", metric=["alias_structure", "clear_effects"])
    assert not [chain for chain in found["alias_structure"] if "Block" in chain]
    assert found["clear_effects"]["confounded_with_blocks"] == []


def test_random_blocks_confound_nothing() -> None:
    """Blocks named as a random effect are not fixed blocks: their words are estimated between the blocks."""
    clear = evaluate_design(_two_cubed_in_four_blocks(), metric="clear_effects", random_effects={"Block": 1.0})
    assert "confounded_with_blocks" not in clear["clear_effects"]
