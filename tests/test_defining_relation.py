"""The defining relation of a fraction, on request, up to 24 generators (#788 A9, #1593).

A design lists its defining relation up to ten generators (1023 words). Montgomery's Appendix
Table X (design z) is the saturated 2^(15-11) in 16 runs, whose relation has 2047 words; the
design lists none of them, and ``defining_relation(design)`` works them all out. These tests hold
it to the definition: a word is in the relation when its product column is the same on every run.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import warnings
from collections import Counter

import numpy as np
import pytest

from process_improve.experiments import (
    Factor,
    defining_relation,
    designs_screening,
    evaluate,
    evaluate_design,
    generate_design,
)
from process_improve.experiments.designs_screening import _defining_word_masks, _resolution

FIFTEEN = "ABCDEFGHJKLMNOP"


def fraction(names, **options):
    factors = [Factor(name=name, low=-1, high=1) for name in names]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # no center runs, so no pure error: wanted here
        return generate_design(factors, design_type="fractional_factorial", n_center_points=0, **options)


def words_constant_on_every_run(design) -> set[str]:
    """Return every word whose product column is +1 or -1 on all runs, by trying each of the 2^k - 1 words."""
    signs = design.design[list(design.factor_names)].to_numpy(dtype=float)
    runs = (signs < 0).astype(np.int64) @ (1 << np.arange(signs.shape[1], dtype=np.int64))
    words = np.arange(1, 1 << signs.shape[1], dtype=np.int64)
    odd = np.bitwise_count(words[:, None] & runs[None, :]) % 2  # 1 where the word's product is -1 on that run
    constant = (odd == odd[:, :1]).all(axis=1)
    found = set()
    for word, first in zip(words[constant], odd[constant, 0], strict=True):
        letters = "".join(name for i, name in enumerate(design.factor_names) if int(word) >> i & 1)
        found.add(("I=-" if first else "I=") + letters)
    return found


def test_the_saturated_2_to_the_15_minus_11_has_2047_words():
    design = fraction(FIFTEEN, resolution=3)
    assert design.n_runs == 16
    assert len(design.generators) == 11
    assert design.defining_relation is None, "past ten generators the design lists no relation"
    assert "defining_relation(design) lists them all" in design.metadata["defining_relation_note"]
    relation = defining_relation(design)
    assert len(relation) == 2**11 - 1
    assert set(relation) == words_constant_on_every_run(design)
    assert min(len(word.removeprefix("I=")) for word in relation) == 3, "resolution III"


def test_the_order_is_shortest_first_then_by_factor():
    relation = defining_relation(fraction(FIFTEEN, resolution=3))
    lengths = [len(word.removeprefix("I=")) for word in relation]
    assert lengths == sorted(lengths)


def test_a_relation_the_design_lists_is_the_same_list():
    """Montgomery's Table 8.14: the 16-run fraction for 12 factors has 16 words of length three."""
    design = fraction("ABCDEFGHJKLM", resolution=3)
    assert design.n_runs == 16
    assert defining_relation(design) == design.defining_relation
    assert len(design.defining_relation) == 255
    assert sum(len(word) == len("I=ABC") for word in design.defining_relation) == 16


def test_the_signs_of_negated_generators_carry_through():
    design = fraction("ABCDE", generators=["D=-AB", "E=AC"])
    assert defining_relation(design) == design.defining_relation == ["I=-ABD", "I=ACE", "I=-BCDE"]
    assert set(defining_relation(design)) == words_constant_on_every_run(design)


def test_a_full_factorial_has_an_empty_relation():
    factors = [Factor(name=name, low=-1, high=1) for name in "ABC"]
    assert defining_relation(generate_design(factors, design_type="full_factorial")) == []


def test_a_design_with_no_generators_has_no_relation_to_list():
    factors = [Factor(name=name, low=-1, high=1) for name in "ABCDEFG"]
    with pytest.raises(ValueError, match="has no generators, so it has no defining relation"):
        defining_relation(generate_design(factors, design_type="plackett_burman"))


def test_a_fraction_of_more_than_24_generators_is_built_without_listing_its_words():
    """45 factors in 64 runs have 2**39 words: listing them to find the resolution ran out of memory (#1593).

    What lists them all refuses at once, with the resolution where it can, instead of running out of memory.
    """
    design = fraction([f"X{i}" for i in range(45)], budget=64)
    assert design.n_runs == 64
    assert design.metadata["resolution"] == 3
    assert "549755813887 words" in design.metadata["defining_relation_note"]
    assert "too many to list" in design.metadata["defining_relation_note"]
    with pytest.raises(ValueError, match=r"549,755,813,887 words, more than the 16,777,215 .+ 3 letters"):
        defining_relation(design)
    with pytest.raises(ValueError, match=r"39 generators has 549,755,813,887 words, more than the 16,777,215"):
        evaluate_design(design, metric=["defining_relation"])
    assert evaluate_design(design, metric=["resolution"])["resolution"] == 3


@pytest.mark.parametrize("max_alias_order", [1, 2, 3])
def test_the_coset_chains_and_counted_words_are_those_the_listed_relation_gives(monkeypatch, max_alias_order):
    """The chains come from each effect's coset and the word lengths are counted, not listed (#1593).

    Forcing the listed path on the same designs gives the same answers: signs, factor names of more
    than one letter, and a blocked fraction included.
    """
    metrics = ["alias_structure", "clear_effects", "minimum_aberration", "resolution"]
    designs = [
        fraction("ABCDEFGHJ", budget=16),
        fraction("ABCDEFG", resolution=3),
        fraction("ABCDEFGH", budget=16),
        fraction("ABCDE", generators=["D=-AB", "E=-AC"]),
        fraction([f"X{i}" for i in range(1, 8)], budget=8),
        fraction("ABCDEF", generators=["E=ABC", "F=-BCD"], n_blocks=4),
    ]
    designs = [dataclasses.replace(design, resolution=None) for design in designs]  # worked out, not read

    def found():
        return [evaluate_design(design, metric=metrics, max_alias_order=max_alias_order) for design in designs]

    coset = found()
    monkeypatch.setattr(evaluate, "_MOST_COSET_EFFECTS", 0)
    monkeypatch.setattr(evaluate, "_counted", lambda *_: False)
    assert found() == coset


def test_a_signed_chain_reads_each_alias_with_the_sign_of_its_word():
    """D = -AB and E = -AC: I = -ABD = -ACE = BCDE, so D = -AB + BCE up to three factors."""
    chains = evaluate_design(fraction("ABCDE", generators=["D=-AB", "E=-AC"]), metric=["alias_structure"])
    assert chains["alias_structure"][:6] == [
        "A = -BD - CE",
        "B = -AD + CDE",
        "C = -AE + BDE",
        "D = -AB + BCE",
        "E = -AC + BCD",
        "BC = DE - ABE - ACD",
    ]


def test_a_letter_repeated_in_a_generator_cancels():
    """E = AABC is E = BC, as A times A is the identity: the one word is BCE, so the resolution is 3."""
    design = dataclasses.replace(fraction("ABCDE", generators=["E=AABC"]), resolution=None)
    found = evaluate_design(design, metric=["defining_relation", "resolution", "minimum_aberration", "alias_structure"])
    assert found["defining_relation"] == ["I=BCE"]
    assert found["resolution"] == 3
    assert found["minimum_aberration"]["wordlength_pattern"] == [1]
    assert found["alias_structure"][:3] == ["B = CE", "C = BE", "E = BC"]


def test_a_fraction_of_more_than_24_generators_has_its_alias_chains_and_word_counts():
    """45 factors in 64 runs: the alias chains, the clear effects and the word-length pattern, in under a second."""
    names = [f"X{i}" for i in range(45)]
    design = fraction(names, budget=64)
    found = evaluate_design(design, metric=["alias_structure", "clear_effects", "minimum_aberration"])
    chains = found["alias_structure"]
    assert len(chains) == 63, "64 runs hold the mean and 63 chains"
    assert {effect for chain in chains for effect in chain.split(" = ") if ":" not in effect} == set(names)
    pattern = found["minimum_aberration"]["wordlength_pattern"]
    assert sum(pattern) == 2**39 - 1, "every one of the 2**39 - 1 words has a length"
    assert pattern[0] == len(words_of_length_three(design))
    assert found["clear_effects"] == {"main_effects": [], "two_factor_interactions": []}, "resolution III: none clear"


def words_of_length_three(design) -> set[frozenset[int]]:
    """Return the three-letter words, found as the triples of columns whose product is constant."""
    columns = design.design[[f"X{i}" for i in range(45)]].to_numpy(dtype=int)
    return {
        frozenset(triple)
        for triple in itertools.combinations(range(45), 3)
        if len(set(columns[:, list(triple)].prod(axis=1))) == 1
    }


def test_alias_chains_of_too_many_effects_past_24_generators_are_refused(monkeypatch):
    """45 factors in 64 runs to four factors are 164,220 effects, grouped at once; past the limit the error names it."""
    design = fraction([f"X{i}" for i in range(45)], budget=64)
    assert len(evaluate_design(design, metric=["alias_structure"], max_alias_order=4)["alias_structure"]) == 63
    monkeypatch.setattr(evaluate, "_MOST_COSET_EFFECTS", 1000)
    with pytest.raises(ValueError, match=r"1,035 effects of up to max_alias_order=2 .+ Lower max_alias_order"):
        evaluate_design(design, metric=["alias_structure"], max_alias_order=2)


def test_the_relation_is_listed_up_to_the_limit_and_refused_past_it(monkeypatch):
    """The limit is 2**24 - 1 words; at seven words, three generators are listed and four refused."""
    monkeypatch.setattr(designs_screening, "MAX_RELATION_WORDS", 7)
    assert len(defining_relation(fraction("ABCDEF", budget=8))) == 7
    with pytest.raises(ValueError, match="15 words, more than the 7 it can list"):
        defining_relation(fraction("ABCDEFG", budget=8))


def test_a_blocked_fraction_of_more_than_twenty_generators_is_built():
    design = fraction([f"X{i}" for i in range(45)], budget=64, n_blocks=16)
    assert design.design.groupby("Block").size().tolist() == [4] * 16


def test_the_resolution_is_the_shortest_word_the_listing_finds():
    """Worked from the 2**(k - p) codewords where the words are more, for random generators.

    The derived factors sit anywhere among the factors, letters repeat, and a word can cancel to its derived factor
    alone (``D=AA``, resolution 1).
    """
    rng = np.random.default_rng(0)
    counted = 0
    for _ in range(500):
        n_base, p = int(rng.integers(2, 7)), int(rng.integers(1, 8))
        order = rng.permutation(n_base + p).tolist()
        base = order[:n_base]
        generators = [(lhs, rng.choice(base, size=int(rng.integers(1, n_base + 2))).tolist()) for lhs in order[n_base:]]
        listed = min(mask.bit_count() for mask, _ in _defining_word_masks(generators))
        assert _resolution(n_base + p, generators) == listed
        counted += p > n_base
    assert counted > 200


def _resolution_up_to_four(masks: list[int]) -> int | None:
    """Return the shortest word of one to four letters, or None: counted from the columns, not from the words.

    A column is the set of base factors whose product it is, as a mask; a word is a set of columns whose masks
    cancel. Four columns cancel when two pairs of them have the same product, and each such set holds three such
    splits; splits whose pairs share a column are two equal columns and a third.
    """
    k = len(masks)
    equal = sum(math.comb(n, 2) for n in Counter(masks).values())
    triples = sum(
        sum(1 for m in masks[j + 1 :] if m == masks[i] ^ masks[j]) for i, j in itertools.combinations(range(k), 2)
    )
    pairs = Counter(masks[i] ^ masks[j] for i, j in itertools.combinations(range(k), 2))
    quadruples = (sum(math.comb(n, 2) for n in pairs.values()) - equal * (k - 2)) // 3
    counts = [masks.count(0), equal, triples, quadruples]
    return next((length for length, count in enumerate(counts, start=1) if count), None)


def test_the_resolution_past_128_runs_and_66_factors_is_the_shortest_word_counted_directly():
    """Past 128 runs and up to 120 factors the counting path still finds the shortest word (#1593).

    The words of up to four letters are counted from the columns directly, whatever their number. Seventy factors
    in 256 runs whose derived columns each have an odd number of base factors have no word of three letters:
    resolution IV.
    """
    rng = np.random.default_rng(1)
    found = Counter()
    for case in range(30):
        n_base = int(rng.integers(7, 10))
        # distinct columns of two base factors or more; every third case odd ones only, which leave no 3-letter word
        columns = [m for m in range(1, 2**n_base) if m.bit_count() > 1 and (case % 3 or m.bit_count() % 2)]
        k = int(rng.integers(2 * n_base + 1, min(n_base + len(columns), 121)))
        masks = [1 << i for i in range(n_base)] + rng.choice(columns, size=k - n_base, replace=False).tolist()
        if case % 5 == 0:
            masks[-1] = masks[-2]  # two equal columns: a 2-letter word
        generators = [(n_base + i, [j for j in range(n_base) if m >> j & 1]) for i, m in enumerate(masks[n_base:])]
        direct = _resolution_up_to_four(masks)
        assert _resolution(k, generators) == direct if direct is not None else _resolution(k, generators) >= 5
        found[direct, k > 66] += 1
    assert {(2, True), (3, True), (4, True)} <= set(found)

    odd = [list(word) for size in (3, 5, 7) for word in itertools.combinations(range(8), size)][:62]
    generators = [(8 + i, word) for i, word in enumerate(odd)]
    masks = [1 << i for i in range(8)] + [sum(1 << i for i in word) for word in odd]
    assert _resolution_up_to_four(masks) == 4
    assert _resolution(70, generators) == 4


def test_fifty_factors_in_thirty_two_blocks_are_built_in_seconds(monkeypatch):
    """The block exchange scored each swap afresh, at least the 8128 pairs of 128 runs, in 27 s (#1593).

    Screened from one inverse, it scores afresh only the swaps that may gain: about 1600.
    """
    from process_improve.experiments import _blocking

    scored = []
    information = _blocking._within_block_information

    def counted(x, labels, n_blocks):
        scored.append(1)
        return information(x, labels, n_blocks)

    monkeypatch.setattr(_blocking, "_within_block_information", counted)
    design = fraction([f"X{i}" for i in range(50)], budget=128, n_blocks=32)
    assert design.design.groupby("Block").size().tolist() == [4] * 32
    assert len(scored) < 4000, "fewer than half the 8128 pairs are scored afresh"
