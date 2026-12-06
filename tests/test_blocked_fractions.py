"""A fractional factorial in blocks: the fraction is chosen so that the blocks fit (#1593).

Five factors in 16 runs are the resolution V half fraction ``E=ABCD``. Eight blocks of two runs need
seven block contrasts that are closed under multiplication and hold no main effect, and that
fraction has none: the resolution IV fraction ``E=ABC`` has. These tests check, against direct
enumeration that shares no code with the library's searches:

- whether a fraction splits into blocks at all (:func:`block_tails`);
- that a fraction of ``k`` factors in ``n`` runs that splits into ``2^b`` blocks exists exactly when
  ``k <= n - 2^b``, as counting the columns says;
- that the fraction chosen has the least aberration among all fractions that split;
- that the design is the usual one whenever the usual one splits.
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pytest

from process_improve.experiments import Factor, generate_design
from process_improve.experiments._blocking import _any_clear_words, _tail, block_tails
from process_improve.experiments.trade_off import (
    SearchLimitError,
    _candidate_words,
    _factor_names,
    blocked_minimum_aberration_generators,
    minimum_aberration_generators,
)
from process_improve.tool_spec import execute_tool_call


# --------------------------------------------------------------------------- direct enumeration
def _columns(n_base: int, words: tuple[str, ...]) -> list[int]:
    """Return each factor's column as a bit mask over the base factors: the base factors, then the words."""
    letters = _factor_names(n_base)
    return [1 << i for i in range(n_base)] + [sum(1 << letters.index(c) for c in word) for word in words]


def _span(masks: tuple[int, ...]) -> set[int]:
    group = {0}
    for mask in masks:
        group |= {g ^ mask for g in group}
    return group


def _splits_by_enumeration(columns: list[int], n_base: int, b: int) -> bool:
    """Whether ``b`` free columns exist whose ``2^b - 1`` products are all free: every choice is tried."""
    free = sorted(set(range(1, 2**n_base)) - set(columns))
    return any(
        len(group := _span(combo)) == 2**b and not group & set(columns) for combo in itertools.combinations(free, b)
    )


def _pattern(columns: list[int]) -> tuple[int, ...]:
    """Word-length pattern ``(A3, A4, ...)`` from the defining words themselves, listed one by one."""
    k = len(columns)
    counts = [0] * (k + 1)
    for mask in range(1, 2**k):
        product = 0
        for i in range(k):
            if mask >> i & 1:
                product ^= columns[i]
        if product == 0:
            counts[mask.bit_count()] += 1
    return tuple(counts[3:])


def _relation(n_base: int, columns: list[int]) -> list[int]:
    """Return the generators' words as bit masks over the factors: each extra factor times its word."""
    return [columns[j] | 1 << j for j in range(n_base, len(columns))]


def _design(names: str, **options):
    factors = [Factor(name=name, low=-1, high=1) for name in names]
    return generate_design(factors, design_type="fractional_factorial", n_center_points=0, random_state=3, **options)


# --------------------------------------------------------------------------- does a fraction split?
@pytest.mark.parametrize("n_base", [3, 4])
def test_whether_a_fraction_splits_agrees_with_trying_every_set_of_block_words(n_base: int) -> None:
    """Every fraction of 8 runs, and 300 of 16 runs, in 2, 4, ... blocks: the search and the enumeration agree."""
    rng = np.random.default_rng(n_base)
    words = _candidate_words(n_base)
    every = [combo for size in range(len(words) + 1) for combo in itertools.combinations(words, size)]
    chosen = every if n_base == 3 else [every[i] for i in rng.choice(len(every), 300, replace=False)]
    for extra in chosen:
        columns = _columns(n_base, extra)
        for b in range(1, n_base + 1):
            tails = block_tails(len(columns), n_base - b, _relation(n_base, columns))
            assert (tails is not None) == _splits_by_enumeration(columns, n_base, b), (extra, b)


def test_the_tails_define_blocks_that_hold_no_main_effect() -> None:
    """The tails are not zero, vanish on the defining relation, and leave at least ``2^b - 1`` block contrasts."""
    n_base, extra, b = 5, ("ABC", "ADE", "BCDE"), 3
    columns = _columns(n_base, extra)
    k = len(columns)
    relation = _relation(n_base, columns)
    tails = block_tails(k, n_base - b, relation)
    assert tails is not None
    assert all(tails)
    defining = _span(tuple(relation))
    assert not any(_tail(word, tails) for word in defining)
    contrasts = [word for word in range(1, 2**k) if not _tail(word, tails) and word not in defining]
    assert len(contrasts) >= (2**b - 1) * len(defining)  # each contrast with its aliases
    assert all(word.bit_count() > 1 for word in contrasts)


def test_a_design_with_no_room_for_the_blocks_has_no_tails() -> None:
    """Seven factors fill the seven columns of 8 runs: no column is left for a block contrast."""
    columns = _columns(3, ("AB", "AC", "BC", "ABC"))
    assert block_tails(7, 2, _relation(3, columns)) is None
    with pytest.raises(ValueError, match="Every way of splitting this 8-run design into 2 blocks"):
        _any_clear_words([], 8, 7, 2, sorted(_span(tuple(_relation(3, columns)))))


# --------------------------------------------------------------------------- the fraction that is chosen
@pytest.mark.parametrize("n_base", [3, 4])
def test_fractions_that_split_exist_exactly_when_the_columns_suffice(n_base: int) -> None:
    """``2^b`` blocks take ``2^b - 1`` columns, so ``k`` factors fit when ``k <= n - 2^b``: checked both ways."""
    n_runs = 2**n_base
    words = _candidate_words(n_base)
    for n_extra, b in itertools.product(range(1, len(words) + 1), range(1, n_base + 1)):
        k = n_base + n_extra
        exists = any(
            _splits_by_enumeration(_columns(n_base, extra), n_base, b)
            for extra in itertools.combinations(words, n_extra)
        )
        assert exists == (k <= n_runs - 2**b), (k, b)
        if exists:
            blocked_minimum_aberration_generators(n_runs, k, 2**b)
        else:
            with pytest.raises(ValueError, match=rf"leaves {n_runs - 2**b} for the factors"):
                blocked_minimum_aberration_generators(n_runs, k, 2**b)


@pytest.mark.parametrize(
    ("n_base", "sizes"),
    [(3, range(1, 5)), *(pytest.param(*case, marks=pytest.mark.slow) for case in [(4, range(1, 12)), (5, (1, 2))])],
)
def test_the_fraction_has_the_least_aberration_of_those_that_split(n_base: int, sizes: range) -> None:
    """Every generator set is listed, kept when it splits, and scored by its defining words, counted one by one."""
    n_runs = 2**n_base
    words = _candidate_words(n_base)
    for n_extra, b in itertools.product(sizes, range(1, n_base)):
        k = n_base + n_extra
        if k > n_runs - 2**b:
            continue
        best = min(
            _pattern(columns)
            for extra in itertools.combinations(words, n_extra)
            if _splits_by_enumeration(columns := _columns(n_base, extra), n_base, b)
        )
        generators = blocked_minimum_aberration_generators(n_runs, k, 2**b)
        columns = _columns(n_base, tuple(g.split("=")[1] for g in generators))
        assert _splits_by_enumeration(columns, n_base, b), (k, b, generators)
        assert _pattern(columns) == best, (k, b, generators)


def test_the_usual_fraction_is_matched_whenever_it_splits() -> None:
    """Where the minimum-aberration fraction splits, the fraction chosen for the blocks is as good."""
    matched = 0
    for k, n_runs in itertools.product(range(4, 10), (8, 16, 32)):
        n_base = n_runs.bit_length() - 1
        if k <= n_base or k >= n_runs:
            continue
        usual = _columns(n_base, tuple(g.split("=")[1] for g in minimum_aberration_generators(n_runs, k)))
        for b in range(1, n_base):
            if block_tails(k, n_base - b, _relation(n_base, usual)) is None:
                continue
            generators = blocked_minimum_aberration_generators(n_runs, k, 2**b)
            assert _pattern(_columns(n_base, tuple(g.split("=")[1] for g in generators))) == _pattern(usual)
            matched += 1
    assert matched >= 20


def test_the_search_refuses_what_it_cannot_do() -> None:
    with pytest.raises(ValueError, match=r"splits into 2, 4, 8, \.\.\. blocks; got n_blocks=3"):
        blocked_minimum_aberration_generators(16, 5, 3)
    with pytest.raises(ValueError, match="5 factors in 32 runs is not a fractional factorial"):
        blocked_minimum_aberration_generators(32, 5, 2)
    with pytest.raises(ValueError, match="power of 2"):
        blocked_minimum_aberration_generators(12, 5, 2)
    with pytest.raises(SearchLimitError, match=r"would have to score 657,800 generator sets.+block_generators"):
        blocked_minimum_aberration_generators(64, 13, 32)


# --------------------------------------------------------------------------- the design
def test_five_factors_in_16_runs_and_8_blocks() -> None:
    """The case of the issue: the resolution IV fraction, in eight blocks of a run and its mirror image."""
    with pytest.warns(UserWarning, match=r"E=ABCD; resolution 5\) cannot be split into 8 blocks") as caught:
        design = _design("ABCDE", n_blocks=8)
    assert design.generators == ["E=ABC"]
    assert design.resolution == 4
    assert design.n_runs == 16
    note = design.metadata["fraction_note"]
    assert note in [str(w.message) for w in caught]
    assert "among those that can: E=ABC; resolution 4" in note
    runs = design.design
    assert runs.groupby("Block").size().tolist() == [2] * 8
    assert (runs.groupby("Block")[list("ABCDE")].sum() == 0).all().all(), "each main effect is clear of the blocks"
    assert np.array_equal(runs["E"], runs["A"] * runs["B"] * runs["C"])
    blocking = design.metadata["blocking"]
    assert len(blocking["confounded_with"]) == 7
    # Each block contrast is a two-factor interaction or the alias of one: the 10 interactions are 7 columns.
    assert all(min(len(word), *map(len, blocking["aliases"][word])) == 2 for word in blocking["confounded_with"])


def test_a_fraction_that_splits_is_kept() -> None:
    """Four blocks fit the half fraction, so it is the design, with no note."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        design = _design("ABCDE", n_blocks=4)
    assert not [w for w in caught if "cannot be split" in str(w.message)]
    assert design.generators == ["E=ABCD"]
    assert "fraction_note" not in design.metadata
    assert design.design.groupby("Block").size().tolist() == [4] * 4


@pytest.mark.slow
def test_a_budget_sizes_the_fraction_that_is_replaced() -> None:
    """Seven factors in 32 runs and 16 blocks: the tabulated fraction has a word of odd length, so it cannot."""
    with pytest.warns(UserWarning, match="cannot be split into 16 blocks"):
        design = _design("ABCDEFG", budget=32, n_blocks=16)
    assert design.generators == ["F=ABC", "G=ADE"]
    assert design.resolution == 4
    runs = design.design
    assert (runs.groupby("Block")[list("ABCDEFG")].sum() == 0).all().all()


def test_the_resolution_asked_for_is_kept() -> None:
    """No resolution V fraction of five factors in 16 runs splits into 8 blocks; resolution IV is given when asked."""
    with pytest.raises(ValueError, match=r"both reaches resolution=5 and splits into 8 blocks.+reach resolution 4"):
        _design("ABCDE", n_blocks=8, resolution=5)
    with pytest.warns(UserWarning, match="cannot be split into 8 blocks"):
        assert _design("ABCDE", n_blocks=8, resolution=4).resolution == 4


def test_no_fraction_fits_more_blocks_than_the_columns_allow() -> None:
    """Five factors in 8 runs leave two columns, and four blocks take three: the refusal is the blocking's."""
    with pytest.raises(ValueError, match="confounds a main effect with blocks"):
        _design("ABCDE", budget=8, n_blocks=4)
    with pytest.raises(ValueError, match=r"splits into 2, 4, 8, \.\.\. blocks; got n_blocks=3"):
        _design("ABCDE", n_blocks=3)


def test_generators_that_are_given_are_kept() -> None:
    """The user's fraction is not replaced: it is blocked, or refused, as it is."""
    with pytest.raises(ValueError, match="confounds a main effect with blocks"):
        _design("ABCDE", generators=["E=ABCD"], n_blocks=8)


def test_too_many_fractions_to_score_is_said() -> None:
    with pytest.raises(SearchLimitError, match="Supply the generators and the block generators yourself"):
        _design("ABCDEFGHJKLMN", budget=64, n_blocks=32)


@pytest.mark.slow
def test_a_given_fraction_that_splits_is_no_longer_refused() -> None:
    """Nine factors in 32 runs, every generator a word of three base factors: sixteen blocks of mirror images.

    The block search scores the words it has room for; here those hold no set that splits, and the
    search for any split finds the one there is.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        design = _design("ABCDEFGHJ", generators=["F=ABC", "G=ABD", "H=ACE", "J=ADE"], n_blocks=16)
    runs = design.design
    assert runs.groupby("Block").size().tolist() == [2] * 16
    assert (runs.groupby("Block")[list("ABCDEFGHJ")].sum() == 0).all().all()
    assert len(design.metadata["blocking"]["confounded_with"]) == 15


def test_the_tool_makes_the_design() -> None:
    factors = [{"name": name, "low": -1, "high": 1} for name in "ABCDE"]
    result = execute_tool_call(
        "generate_design", {"factors": factors, "design_type": "fractional_factorial", "n_blocks": 8}
    )
    assert result["generators"] == ["E=ABC"]
    assert "E=ABC; resolution 4" in result["metadata"]["fraction_note"]
