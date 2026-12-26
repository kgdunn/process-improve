"""What ``augment_design`` says of effects that were aliased, against the rank and the inverse of the combined runs."""

from __future__ import annotations

import itertools
import re

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import augment_design
from process_improve.experiments.augment import _alias_changes

IN_FULL = "in the model of every main effect and two-factor interaction"
ALONE = "in a model of the main effects and the pair, not of every interaction"
NEITHER = "not estimable together beside the main effects"

FRACTIONS = {
    "2^(4-1)": (3, ["D=ABC"]),
    "2^(5-2)": (3, ["D=AB", "E=AC"]),
    "2^(6-2)": (4, ["E=ABC", "F=BCD"]),
    "2^(7-4)": (3, ["D=AB", "E=AC", "F=BC", "G=ABC"]),
}


def _fraction(base: int, generators: list[str]) -> pd.DataFrame:
    runs = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=base)), columns=list("ABCDEFG"[:base]))
    for generator in generators:
        name, word = generator.split("=")
        runs[name] = runs[list(word)].prod(axis=1)
    return runs


def _column(runs: pd.DataFrame, effect: str) -> np.ndarray:
    return runs[effect.split(":")].prod(axis=1).to_numpy()


def _inflation(runs: pd.DataFrame, effects: list[str], effect: str, block: np.ndarray | None = None) -> float | None:
    """Return the effect's variance inflation in a model of ``effects``, or None where the runs do not estimate it.

    The effect is estimable when leaving its column out lowers the rank of the model matrix. Its variance inflation
    is 1 / (1 - R squared) of its column regressed on the others. ``block`` marks the runs of a second block, whose
    shift is then a term of the model.
    """
    beside = [np.ones(len(runs)), *([] if block is None else [block])]
    others = np.column_stack([*beside, *(_column(runs, e) for e in effects if e != effect)])
    column = _column(runs, effect)
    if np.linalg.matrix_rank(np.column_stack([others, column])) == np.linalg.matrix_rank(others):
        return None
    residual = column - others @ np.linalg.lstsq(others, column, rcond=None)[0]
    return float(((column - column.mean()) ** 2).sum() / (residual @ residual))


def _said(explanation: str) -> dict[tuple[str, str], tuple[str, float, list[float]]]:
    """Read each correlated pair out of the explanation: the model it is said to be estimable in, |r| and inflation.

    One variance inflation is printed where both effects have the same, and is read as both.
    """
    pairs = {}
    for line in explanation.splitlines():
        words = next((w for w in (IN_FULL, ALONE, NEITHER) if w in line), None)
        for a, b, r, _, inflation in re.findall(
            r"([A-G:]+) with ([A-G:]+) \(\|r\| = ([\d.]+)(, variance inflation ([\d.]+(?: and [\d.]+)?))?\)", line
        ):
            assert words is not None, line
            both = [float(v) for v in inflation.split(" and ")] if inflation else []
            pairs[a, b] = (words, float(r), both * 2 if len(both) == 1 else both)
    return pairs


class TestThePairsASemifoldSeparates:
    """EX7B-06: they were "not estimable independently of each other", which the combined runs do estimate."""

    @pytest.mark.filterwarnings("ignore:The blocks are confounded with:UserWarning")
    @pytest.mark.parametrize("blocked", [False, True])
    @pytest.mark.parametrize("name", FRACTIONS)
    def test_each_pair_is_said_to_be_estimable_where_it_is(self, name: str, blocked: bool) -> None:
        """With the new runs in a block, its shift is in each model: A and B:D of a 2^(5-2) are then one with it."""
        base, generators = FRACTIONS[name]
        before = _fraction(base, generators)
        result = augment_design(before, "semifold", generators=generators, new_runs_block=blocked)
        runs = pd.DataFrame(result["augmented_design"]).drop(columns="Block", errors="ignore")
        block = (np.arange(len(runs)) >= len(before)).astype(float) if blocked else None
        mains = list(runs.columns)
        every = [*mains, *(f"{a}:{b}" for a, b in itertools.combinations(mains, 2))]
        said = _said(result["explanation"])
        separated = set()
        for a, b in itertools.combinations(every, 2):
            aliased = abs(_column(before, a) @ _column(before, b)) == len(before)
            r = abs(np.corrcoef(_column(runs, a), _column(runs, b))[0, 1])
            if not aliased or not 1e-9 < r < 1 - 1e-9:
                continue
            separated.add((a, b))
            words, inflation = IN_FULL, [_inflation(runs, every, e, block) for e in (a, b)]
            if None in inflation:
                words, inflation = ALONE, [_inflation(runs, [*mains, a, b], e, block) for e in (a, b)]
            if None in inflation:
                words, inflation = NEITHER, []
            assert said[a, b] == (words, pytest.approx(r, abs=0.0051), pytest.approx(inflation, abs=0.0051)), (a, b)
        assert set(said) == separated
        assert "not estimable independently" not in result["explanation"]
        assert ("Each of these models holds the shift between" in result["explanation"]) == blocked

    def test_a_block_of_the_new_runs_takes_two_pairs_of_the_five_factor_semifold(self) -> None:
        """A is at one level in the new runs, and B:D and C:E differ from it only there: the shift is one with them."""
        before = _fraction(3, ["D=AB", "E=AC"])
        alone, blocked = (
            _said(augment_design(before, "semifold", generators=["D=AB", "E=AC"], new_runs_block=block)["explanation"])
            for block in (False, True)
        )
        assert {pair: words for pair, (words, _, _) in alone.items() if pair[0] == "A"} == {
            ("A", "B:D"): ALONE,
            ("A", "C:E"): ALONE,
        }
        assert {pair: words for pair, (words, _, _) in blocked.items() if pair[0] == "A"} == {
            ("A", "B:D"): NEITHER,
            ("A", "C:E"): NEITHER,
        }

    def test_the_four_factor_semifold_estimates_all_six_interactions(self) -> None:
        """Mee and Peralta (2000): twelve runs estimate the eleven coefficients, each interaction at 1.5 times."""
        result = augment_design(_fraction(3, ["D=ABC"]), "semifold", generators=["D=ABC"])
        pairs = _said(result["explanation"])
        assert set(pairs) == {("A:B", "C:D"), ("A:C", "B:D"), ("A:D", "B:C")}
        assert {(words, *inflation) for words, _, inflation in pairs.values()} == {(IN_FULL, 1.5, 1.5)}

    def test_two_effects_of_a_pair_can_have_different_inflation(self) -> None:
        """Four runs beside a 2^(3-1), chosen by hand: C and A:B are then correlated, and not equally inflated."""
        before = _fraction(2, ["C=AB"])
        added = pd.DataFrame([[1, 1, -1], [-1, -1, -1], [1, -1, 1], [1, 1, 1]], columns=list("ABC"), dtype=float)
        runs = pd.concat([before, added], ignore_index=True)
        said = _said("\n".join(_alias_changes(before, runs, list("ABC"))))
        every = ["A", "B", "C", "A:B", "A:C", "B:C"]
        assert set(said) == {("A", "B:C"), ("B", "A:C"), ("C", "A:B")}
        for (a, b), (words, _, inflation) in said.items():
            assert words == IN_FULL
            assert inflation == pytest.approx([_inflation(runs, every, e) for e in (a, b)], abs=0.0051)
        assert said["C", "A:B"][2][0] < said["C", "A:B"][2][1]
