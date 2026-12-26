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

from process_improve.experiments import Factor, _blocking, generate_design, trade_off
from process_improve.experiments._blocking import (
    _any_clear_words,
    _sets_of_blocks,
    _tail,
    _word_mask,
    block_tails,
    confounding_blocks,
    defining_subgroup,
)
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


@pytest.fixture
def little_work(monkeypatch: pytest.MonkeyPatch):
    """Give the branch and bound no work, so it refuses at once; no refusal stays cached after."""
    caches = [blocked_minimum_aberration_generators, minimum_aberration_generators, trade_off._blocked_branch_and_bound]
    for cached in caches:
        cached.cache_clear()
    monkeypatch.setattr(trade_off, "_SEARCH_WORK", 0)
    yield
    for cached in caches:
        cached.cache_clear()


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


@pytest.mark.usefixtures("little_work")
def test_the_search_refuses_at_its_work_limit() -> None:
    message = r"cannot compare their 657,800 generator sets within its work limit.+block_generators"
    with pytest.raises(SearchLimitError, match=message):
        blocked_minimum_aberration_generators(64, 13, 32)


@pytest.mark.usefixtures("little_work")
def test_a_refusal_is_kept_so_the_search_is_not_run_again() -> None:
    for _ in range(2):
        blocked_minimum_aberration_generators.cache_clear()  # it keeps no exception: the branch and bound does
        with pytest.raises(SearchLimitError):
            blocked_minimum_aberration_generators(64, 13, 32)
    assert trade_off._blocked_branch_and_bound.cache_info().hits == 1


def test_past_128_runs_the_branch_and_bound_is_not_tried(monkeypatch: pytest.MonkeyPatch) -> None:
    """A partial set costs too much past 7 base factors for the search to finish: it is refused at once."""
    monkeypatch.setattr(trade_off._AberrationSearch, "run", lambda *_: pytest.fail("searched"))
    with pytest.raises(SearchLimitError, match="within its work limit"):
        blocked_minimum_aberration_generators(256, 12, 2)


@pytest.mark.parametrize(("n_runs", "k", "n_blocks"), [(32, 26, 2), (32, 27, 2), (32, 24, 4), (64, 45, 16)])
def test_fractions_within_the_limit_are_scored_one_by_one(n_runs: int, k: int, n_blocks: int) -> None:
    """Within the limit every set is scored, as the branch and bound would refuse these after 2 to 3 seconds."""
    found = blocked_minimum_aberration_generators(n_runs, k, n_blocks)
    relation = [_word_mask(generator.replace("=", ""), _factor_names(k)) for generator in found]
    assert block_tails(k, (n_runs // n_blocks).bit_length() - 1, relation) is not None


@pytest.mark.parametrize("n_base", [3, 4, pytest.param(5, marks=pytest.mark.slow)])
def test_the_branch_and_bound_finds_the_fraction_that_scoring_every_set_finds(
    monkeypatch: pytest.MonkeyPatch, n_base: int
) -> None:
    """The same generators, ties included, for every number of factors and blocks of 8, 16 or 32 runs."""
    n_runs = 2**n_base
    cases = [(k, 2**b) for b in range(1, n_base) for k in range(n_base + 1, min(n_runs - 2**b, n_base + 9) + 1)]
    scored = {case: blocked_minimum_aberration_generators(n_runs, *case) for case in cases}
    monkeypatch.setattr(trade_off, "_MAX_CANDIDATE_SETS", 0)
    monkeypatch.setattr(trade_off, "_least_aberrant_if_it_splits", lambda *_: None)
    blocked_minimum_aberration_generators.cache_clear()
    try:
        searched = {case: blocked_minimum_aberration_generators(n_runs, *case) for case in cases}
    finally:
        blocked_minimum_aberration_generators.cache_clear()  # no result found under the patched limit stays cached
    assert searched == scored


@pytest.mark.parametrize(
    ("n_runs", "k", "n_blocks", "generators", "pattern"),
    [
        (64, 13, 32, ("G=ABC", "H=ABD", "J=ABE", "K=ACD", "L=ACF", "M=DEF", "N=BCDEF"), [0, 22, 0, 60, 0]),
        (
            64,
            16,
            32,
            ("G=ABC", "H=ABD", "J=ABE", "K=ABF", "L=ACD", "M=ACE", "N=ADF", "O=BEF", "P=ACDEF", "Q=BCDEF"),
            [0, 59, 0, 262, 0],
        ),
        (128, 12, 64, ("H=ABC", "J=DEF", "K=ABDEG", "L=ACDFG", "M=BCEFG"), [0, 3, 0, 24, 0]),
    ],
)
def test_fractions_past_the_old_limit_are_found(n_runs, k, n_blocks, generators, pattern) -> None:
    """0.66 to 5.3 million generator sets, refused before the branch and bound (#1593).

    The generators are those that scoring every set finds, run past its limit: 1 to 8 seconds each.
    """
    found = blocked_minimum_aberration_generators(n_runs, k, n_blocks)
    assert found == generators
    assert trade_off._word_counts(n_runs.bit_length() - 1, found)[3:8] == pattern
    relation = [_word_mask(generator.replace("=", ""), _factor_names(k)) for generator in found]
    assert block_tails(k, (n_runs // n_blocks).bit_length() - 1, relation) is not None


# --------------------------------------------------------------------------- the block words
def _classes(runs: np.ndarray) -> dict[int, tuple[int, int]]:
    """Return each alias class of a two-level fraction, by its column: its shortest word's length, and its interactions.

    The interactions are the two-factor ones aliased together in the class.

    A word's column is the product of its factors' columns, held as the bit mask of the runs at -1, with
    the sign of the first run taken away: two words are aliased when their columns are equal or opposite.
    """
    minus = [sum(1 << int(i) for i in np.flatnonzero(column < 0)) for column in runs.T]
    every_run = (1 << len(runs)) - 1
    classes: dict[int, tuple[int, int]] = {}
    for word in range(1, 2 ** runs.shape[1]):
        column = 0
        for j in range(runs.shape[1]):
            if word >> j & 1:
                column ^= minus[j]
        column = column ^ every_run if column & 1 else column
        shortest, interactions = classes.get(column, (word.bit_count(), 0))
        classes[column] = min(shortest, word.bit_count()), interactions + (word.bit_count() == 2)
    return classes


def _key(contrasts: list[tuple[int, int]]) -> tuple[int, int, list[int]]:
    """Return the search's order of sets of blocks: fewest two-factor interactions, then the longest words."""
    lengths = [length for length, _ in contrasts]
    interactions = sum(count for _, count in contrasts)
    return interactions, lengths.count(2), sorted((-length for length in lengths), reverse=True)


def _best_by_enumeration(runs: np.ndarray, n_blocks: int) -> tuple[int, int, list[int]]:
    """Try every set of ``log2(n_blocks)`` alias classes clear of the main effects, and return the best key."""
    classes = _classes(runs)
    clear = [column for column, (length, _) in classes.items() if column and length >= 2]
    none = (0, 0)
    keys = []
    for combo in itertools.combinations(clear, n_blocks.bit_length() - 1):
        contrasts = _span(combo) - {0}
        if len(contrasts) == n_blocks - 1 and all(classes.get(c, none)[0] >= 2 for c in contrasts):
            keys.append(_key([classes[c] for c in contrasts]))
    return min(keys)


def _chosen(runs: np.ndarray, n_blocks: int) -> tuple[int, int, list[int]]:
    """Return the key of the blocks the library chooses, its words read back as alias classes."""
    classes = _classes(runs)
    names = [chr(ord("A") + j) for j in range(runs.shape[1])]
    blocking = confounding_blocks(runs, n_blocks, names)
    contrasts = []
    for word in blocking.confounded_with:
        column = np.prod(runs[:, [names.index(letter) for letter in word]], axis=1)
        mask = sum(1 << int(i) for i in np.flatnonzero(column * column[0] < 0))
        contrasts.append(classes[mask])
    return _key(contrasts)


@pytest.mark.parametrize(
    ("k", "n_runs", "n_blocks"),
    [
        (6, 16, 4),
        (8, 16, 4),
        (11, 16, 4),
        (12, 16, 4),
        (8, 32, 4),
        (10, 32, 8),
        (12, 32, 8),
        (14, 32, 4),
    ],
)
def test_the_blocks_are_the_best_of_every_set_of_alias_classes(k: int, n_runs: int, n_blocks: int) -> None:
    """Words of one alias class split a fraction alike, so the search scores one word of each and still finds the best.

    The enumeration here shares no code with the search.
    """
    runs = _design("ABCDEFGHJKLMNOP"[:k], budget=n_runs).design.iloc[:, 1:].to_numpy(dtype=float)
    assert runs.shape == (n_runs, k)
    assert _chosen(runs, n_blocks) == _best_by_enumeration(runs, n_blocks)


@pytest.mark.slow
def test_eleven_factors_in_64_runs_and_16_blocks_confound_fewer_interactions() -> None:
    """Scored word by word, the limit kept the longest words and missed the best set.

    That set had 14 block contrasts holding a two-factor interaction (19 interactions in all); the best has 12 (15).
    """
    runs = _design("ABCDEFGHJKL", budget=64).design.iloc[:, 1:].to_numpy(dtype=float)
    best = _best_by_enumeration(runs, 16)
    assert best[:2] == (15, 12)
    assert _chosen(runs, 16) == best


def test_fifteen_factors_in_64_runs_and_16_blocks() -> None:
    """Scored word by word, all 194,580 sets of four alias classes took 100 s; the same best is found at once.

    The fraction of least aberration splits so, with 10 block contrasts that hold 30 two-factor interactions.
    """
    runs = _design("ABCDEFGHJKLMNOP", budget=64).design.iloc[:, 1:].to_numpy(dtype=float)
    assert _chosen(runs, 16) == (30, 10, [-2] * 10 + [-3] * 5)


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


def test_thirteen_factors_in_64_runs_and_32_blocks_are_built() -> None:
    """Refused before the branch and bound (#1593): 658,000 generator sets."""
    runs = _design("ABCDEFGHJKLMN", budget=64, n_blocks=32).design
    assert runs.groupby("Block").size().tolist() == [2] * 32


@pytest.mark.usefixtures("little_work")
def test_too_many_fractions_to_score_is_said() -> None:
    with pytest.raises(SearchLimitError, match="Supply the generators and the block generators yourself"):
        _design("ABCDEFGHJKLMN", budget=64, n_blocks=32)


def test_a_given_fraction_that_splits_is_no_longer_refused() -> None:
    """Nine factors in 32 runs, every generator a word of three base factors: sixteen blocks of mirror images.

    Scored word by word, the sets of words outran the search's limit, and the words it kept held no set
    that splits; the search for any split found the one there is. Scored by alias class, every set is.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        design = _design("ABCDEFGHJ", generators=["F=ABC", "G=ABD", "H=ACE", "J=ADE"], n_blocks=16)
    runs = design.design
    assert runs.groupby("Block").size().tolist() == [2] * 16
    assert (runs.groupby("Block")[list("ABCDEFGHJ")].sum() == 0).all().all()
    assert len(design.metadata["blocking"]["confounded_with"]) == 15


def test_a_fraction_of_twelve_factors_in_64_runs_splits_into_32_pairs() -> None:
    """Every set of blocks is scored, so 32 blocks are found: each a run and its mirror image.

    Scored word by word, the sets of the longest words held none of them.
    """
    generators = ["G=ABC", "H=ABD", "J=ABE", "K=ABF", "L=ACD", "M=ACE"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        design = _design("ABCDEFGHJKLM", generators=generators, n_blocks=32)
    runs = design.design
    assert runs.groupby("Block").size().tolist() == [2] * 32
    assert (runs.groupby("Block")[list("ABCDEFGHJKLM")].sum() == 0).all().all()
    assert len(design.metadata["blocking"]["confounded_with"]) == 31


@pytest.mark.parametrize("n_base", [2, 3, 4, 5])
def test_the_sets_of_blocks_are_counted_by_the_gaussian_binomial(n_base: int) -> None:
    """Every set of ``b`` independent columns spans one set of block contrasts: count the distinct spans."""
    for b in range(1, n_base + 1):
        spans = {
            frozenset(group)
            for combo in itertools.combinations(range(1, 2**n_base), b)
            if len(group := _span(combo)) == 2**b
        }
        assert _sets_of_blocks(n_base, b) == len(spans), (n_base, b)
    assert _sets_of_blocks(n_base, n_base + 1) == 0  # more blocks than runs


def test_the_search_for_any_split_takes_words_that_leave_the_main_effects_clear() -> None:
    """It serves where the sets are too many to score; here it is called with every word of a fraction."""
    generators = ["G=ABC", "H=ABD", "J=ABE", "K=ABF", "L=ACD", "M=ACE"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        runs = _design("ABCDEFGHJKLM", generators=generators).design.iloc[:, 1:].to_numpy(dtype=float)
    subgroup = [0, *defining_subgroup(runs)]
    pool = [word for word in range(1, 2**12) if word not in subgroup]
    words = _any_clear_words(pool, 64, 12, 32, subgroup)
    contrasts = _span(tuple(words)) - {0}
    assert len(contrasts) == 31
    assert min(min((c ^ d).bit_count() for d in subgroup) for c in contrasts) >= 2


@pytest.mark.parametrize(("k", "n_runs", "n_blocks"), [(6, 16, 4), (8, 32, 8), (10, 32, 8)])
def test_the_sets_of_words_find_the_best_blocks_too(
    monkeypatch: pytest.MonkeyPatch, k: int, n_runs: int, n_blocks: int
) -> None:
    """Past the limit on sets of blocks, sets of words are scored, by the same order."""
    runs = _design("ABCDEFGHJKLMNOP"[:k], budget=n_runs).design.iloc[:, 1:].to_numpy(dtype=float)
    monkeypatch.setattr(_blocking, "_MAX_BLOCK_CONTRASTS", 0)
    assert _chosen(runs, n_blocks) == _best_by_enumeration(runs, n_blocks)


def test_a_split_is_found_when_the_words_scored_hold_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """With one set of words scored, any split that leaves the main effects clear is looked for, and found."""
    monkeypatch.setattr(_blocking, "_MAX_BLOCK_CONTRASTS", 0)
    monkeypatch.setattr(_blocking, "_MAX_GENERATOR_SETS", 1)
    design = _design("ABCDEFGHJ", generators=["F=ABC", "G=ABD", "H=ACE", "J=ADE"], n_blocks=16)
    runs = design.design
    assert runs.groupby("Block").size().tolist() == [2] * 16
    assert (runs.groupby("Block")[list("ABCDEFGHJ")].sum() == 0).all().all()


def test_the_tool_makes_the_design() -> None:
    factors = [{"name": name, "low": -1, "high": 1} for name in "ABCDE"]
    result = execute_tool_call(
        "generate_design", {"factors": factors, "design_type": "fractional_factorial", "n_blocks": 8}
    )
    assert result["generators"] == ["E=ABC"]
    assert "E=ABC; resolution 4" in result["metadata"]["fraction_note"]


@pytest.mark.parametrize(("n_runs", "k", "n_blocks", "splits"), [(32, 8, 4, True), (16, 5, 8, False)])
def test_past_the_limit_the_least_aberrant_fraction_serves_when_it_splits(
    monkeypatch: pytest.MonkeyPatch, n_runs: int, k: int, n_blocks: int, splits: bool
) -> None:
    """Many sets to score: the least aberrant fraction of all serves if it splits, as it is the best of those that do.

    When it does not split, the search runs over the fractions that do.
    """
    unblocked = minimum_aberration_generators(n_runs, k)
    searched = blocked_minimum_aberration_generators(n_runs, k, n_blocks)
    monkeypatch.setattr(trade_off, "_MAX_CANDIDATE_SETS", 0)
    blocked_minimum_aberration_generators.cache_clear()
    try:
        assert blocked_minimum_aberration_generators(n_runs, k, n_blocks) == (unblocked if splits else searched)
    finally:
        blocked_minimum_aberration_generators.cache_clear()  # no result found under the patched limit stays cached


@pytest.mark.parametrize(("n_runs", "k"), [(16, 5), (64, 51)])
@pytest.mark.usefixtures("little_work")
def test_past_the_limit_with_no_least_aberrant_fraction_the_search_is_refused(
    monkeypatch: pytest.MonkeyPatch, n_runs: int, k: int
) -> None:
    """No fallback when the least aberrant fraction is past its own limit (16, 5), or past the letters (64, 51).

    The branch and bound runs instead, and here it has no work to do it with.
    """
    monkeypatch.setattr(trade_off, "_MAX_CANDIDATE_SETS", 0)
    with pytest.raises(SearchLimitError, match="within its work limit"):
        blocked_minimum_aberration_generators(n_runs, k, 2)
