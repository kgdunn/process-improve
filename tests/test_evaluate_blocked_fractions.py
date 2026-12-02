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


def test_random_blocks_confound_nothing() -> None:
    """Blocks named as a random effect are not fixed blocks: their words are estimated between the blocks."""
    clear = evaluate_design(_two_cubed_in_four_blocks(), metric="clear_effects", random_effects={"Block": 1.0})
    assert "confounded_with_blocks" not in clear["clear_effects"]
