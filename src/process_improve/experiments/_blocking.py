# (c) Kevin Dunn, 2010-2026. MIT License.

"""Assign the runs of a design to blocks so that block differences disturb the factor effects least.

Two methods, chosen by the design:

- **Whole replicates, then confounding** (regular two-level designs: full factorials and
  fractional factorials). A replicated design first gives whole replicates to the blocks, or to
  sets of blocks: three replicates in three blocks confound nothing. What is left to split is
  split by confounding, alike in every replicate. ``2^b`` blocks are defined by ``b``
  interaction words; every run's block is read off the signs of those words. All ``2^b - 1``
  products of the words
  (the block contrasts) are then confounded with blocks, together with their aliases
  in a fraction. The words are chosen so that no block contrast is a main effect or
  aliased with one, then so that as few two-factor interactions as possible are confounded
  with blocks, aliases of the contrasts included, then for the longest words (minimum
  aberration blocking; Sun, Wu and Chen 1997). With 4
  blocks or more, every set of blocks is scored once, as a subspace of the design's
  columns (:func:`_best_set_of_blocks`), while they number up to a million. With 2 blocks,
  and past that, sets of words are scored, one word of each alias class, as the words of
  a class split the runs alike. Where those are too many to score every set and the sets
  scored hold no split, any set that leaves the main effects clear is taken
  (:func:`block_tails`), so a design is refused only when it has none.
- **Portions** (central composite designs). The axial runs are a block of their own
  and the cube runs fill the others, split by confounding as above, each portion with
  its own center runs (Box and Hunter 1957). The blocks are then orthogonal to every
  linear and interaction term; they are orthogonal to the squares too when each block
  holds the fraction of each factor's sum of squares that it holds of the runs, which
  :func:`process_improve.experiments.designs_response_surface.blocking_alpha` arranges.
- **Fold-over pairs** (definitive screening designs built from a conference matrix).
  Each run and its mirror image go to one block, and the center runs are shared out,
  one to a block when there are as many (Jones and Nachtsheim 2016). A pair sums to
  zero in every numeric factor's column and in every fake factor's, so the blocks are
  orthogonal to all of them. With two-level categorical factors, the runs that do not
  cancel in a categorical column (its center runs, and a pair of the ORTH-augment
  method) go to a block in sets that do, so the blocks are orthogonal to every main
  effect too.
- **Exchange** (every other design). Runs are assigned to blocks of equal size (or
  sizes differing by one) by swapping the blocks of two runs while that raises
  ``det(Xc'Xc)``, with ``Xc`` the model columns centered within each block: the
  information left for the factor effects once each block has its own mean. A
  design whose runs split into orthogonal blocks reaches the unblocked value.

Center runs carry no sign for any word, so the confounding method shares them out
across the blocks in turn. A categorical factor has a level in them, so with one the
center runs can confound a little of its effects with blocks: ``Blocking.partly_confounded_with``
gives the fraction.

References
----------
Box, G. E. P. and Hunter, J. S. (1957). Multi-factor experimental designs for exploring
response surfaces. *Annals of Mathematical Statistics*, 28(1), 195-241.

Jones, B. and Nachtsheim, C. J. (2016). Blocking schemes for definitive screening
designs. *Technometrics*, 58(1), 74-83.

Sun, D. X., Wu, C. F. J. and Chen, Y. (1997). Optimal blocking schemes for 2^n and
2^(n-p) designs. *Technometrics*, 39(3), 298-307.
"""

from __future__ import annotations

import functools
import itertools
import math
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from process_improve._linalg import is_negligible, relative_tolerance
from process_improve._warnings import user_stacklevel
from process_improve.experiments._words import joined

#: Largest number of block-generator sets the confounding search scores exhaustively.
_MAX_GENERATOR_SETS = 200_000
#: Largest number of block contrasts (sets of blocks times the contrasts of each) for which every set of blocks
#: is scored; past it, the sets of the longest words are. 2**26 takes about 2 s.
_MAX_BLOCK_CONTRASTS = 2**26
#: Block contrasts held in memory at once while sets of blocks are scored: about 32 MB of each array.
_CONTRASTS_AT_ONCE = 2**22
#: The longest defining relation, the empty word included, whose words are listed as aliases of the block contrasts:
#: that of 15 factors in 16 runs. Past it only the main effects and two-factor interactions are.
_MAX_RELATION = 2**11
#: The most factors of a regular design that is refused, and not blocked by exchange, when no words split it.
_MOST_FACTORS_REFUSED = 15
#: The most factors whose interactions of every order are looked at for what the blocks explain a part of.
_FEW_FACTORS = 8
#: Random starts and passes of the block exchange.
_EXCHANGE_STARTS = 4
_EXCHANGE_PASSES = 30
#: Gain in ``log det`` an exchange must make to count: less is rounding, which differs between platforms.
_EXCHANGE_GAIN = 1e-10

#: The swaps are screened from one inverse (:func:`_swap_gains`) only while the condition number of the centred
#: columns is under this: past it the inverse is rounding error, even where ``slogdet`` finds a finite value for a
#: singular matrix (a Box-Behnken design of three factors in four blocks).
_SCREEN_CONDITION = 1e8

#: A swap screened above this is scored afresh, which decides; the screen's rounding can put a gain of zero, a swap
#: of two identical runs, on either side of ``_EXCHANGE_GAIN``.
_SCREEN_MARGIN = -1e-6


@dataclass
class Blocking:
    """Block labels (1-based, one per run) and how they were chosen."""

    labels: np.ndarray
    method: str
    generators: list[str] = field(default_factory=list)
    confounded_with: list[str] = field(default_factory=list)
    model: str | None = None
    #: For a central composite design: whether the blocks are orthogonal to every second-order term, squares included.
    orthogonal: bool | None = None
    #: For a fraction: each word confounded with blocks, and the words aliased with it in the fraction.
    aliases: dict[str, list[str]] = field(default_factory=dict)
    #: Effects that the blocks explain a part of, and the fraction of the sum of squares that is.
    partly_confounded_with: dict[str, float] = field(default_factory=dict)


def _word(mask: int, names: list[str]) -> str:
    return joined((name for i, name in enumerate(names) if mask >> i & 1), names)


def _span(masks: list[int]) -> list[int]:
    """Every product (XOR) of a subset of ``masks``, the empty product (0) included."""
    group = {0}
    for m in masks:
        group |= {g ^ m for g in group}
    return sorted(group)


def _tail(word: int, tails: list[int]) -> int:
    """Return the sum (modulo 2) of the tails of a word's letters."""
    total = 0
    for i in range(word.bit_length()):
        if word >> i & 1:
            total ^= tails[i]
    return total


def block_tails(k: int, r: int, relation: list[int]) -> list[int] | None:
    """Give each of ``k`` factors a tail of ``r`` bits that defines blocks with every main effect clear, or None.

    A regular two-level design of ``2**m`` runs splits into ``2**b`` blocks, with no main effect confounded
    with them, when ``2**b - 1`` of its columns hold no factor and are closed under multiplication: the block
    contrasts. Such a set is the columns on which ``r = m - b`` sums of factors (modulo 2) all vanish. A
    factor's *tail* holds its coefficient in each sum, and a word's tail is the sum of its letters' tails. The
    sums are those of columns when every word of ``relation`` (bit masks over the factors: the defining
    relation, or its generators) has tail zero, and no factor is a block contrast when no tail is zero. The
    block contrasts are then the words with tail zero that are not in the defining relation.

    The search gives the factors their tails in turn and checks a word once its last letter has one. Any
    change of the ``r`` sums into ``r`` others with the same common zeros keeps the blocks, so a tail is taken
    from those the earlier tails span, or is the next unit tail: every set of blocks is then met once, and
    None says that there is none.
    """
    due = [[word for word in relation if word.bit_length() - 1 == i] for i in range(k)]
    tails: list[int] = []

    def assign(i: int, rank: int) -> bool:
        if i == k:
            return True
        for new in [*range(1, 2**rank), *([1 << rank] if rank < r else [])]:
            tails.append(new)
            if not any(_tail(word, tails) for word in due[i]) and assign(i + 1, max(rank, new.bit_length())):
                return True
            tails.pop()
        return False

    return tails if assign(0, 0) else None


def _any_clear_words(pool: list[int], n_runs: int, k: int, n_blocks: int, relation: list[int]) -> list[int]:
    """Return words of ``pool`` that split a design of ``n_runs`` runs into ``n_blocks`` blocks, main effects clear.

    They are the first words of the pool, independent of each other and of the defining relation
    (``relation``: its words or its generators), among the block contrasts that :func:`block_tails`
    finds. With blocks of two runs there is one such set of contrasts; with larger blocks there can be
    several, and this one is not chosen for the interactions it confounds.

    Raises
    ------
    ValueError
        If no set of words splits the design so.
    """
    b = n_blocks.bit_length() - 1
    spanned: dict[int, int] = {}  # independent words, each under its leading letter

    def independent(word: int) -> bool:
        while word and (lead := word.bit_length()) in spanned:
            word ^= spanned[lead]
        if word:
            spanned[word.bit_length()] = word
        return bool(word)

    n_base = k - sum(independent(word) for word in relation)
    tails = block_tails(k, n_base - b, [word for word in relation if word])
    if tails is None:
        raise _every_split_confounds(n_runs, n_blocks)
    words: list[int] = []
    for word in pool:
        if len(words) < b and not _tail(word, tails) and independent(word):
            words.append(word)
    return words


class NoConfoundingError(ValueError):
    """No interaction words split a regular two-level design into this many blocks with every main effect clear."""


def _every_split_confounds(n_runs: int, n_blocks: int) -> NoConfoundingError:
    return NoConfoundingError(
        f"Every way of splitting this {n_runs}-run design into {n_blocks} blocks confounds a main effect "
        "with blocks; use fewer blocks or a larger design."
    )


def defining_subgroup(signs: np.ndarray) -> list[int]:
    """Words (bit masks over the columns) whose product is constant over every run of a regular two-level design."""
    return _span(_Fraction.of(signs).generators)[1:]


def is_regular_two_level(design: np.ndarray, centre: np.ndarray | None = None) -> bool:
    """Whether the non-center runs are +/-1 and form a regular fraction (all words either constant or balanced).

    ``centre`` marks the center runs, which a categorical factor's level hides; without it they are the
    rows of zeros. The runs are regular when each of ``2**m`` settings is run equally often, with ``m``
    the number of independent columns: the settings are then all the solutions of the defining relation.
    """
    corners = design[~(np.all(design == 0, axis=1) if centre is None else centre)]
    if len(corners) == 0 or not np.all(np.isin(corners, (-1.0, 1.0))):
        return False
    _, repeats = np.unique(corners, axis=0, return_counts=True)
    return len(repeats) == 2 ** _Fraction.of(corners).n_base and len(set(repeats.tolist())) == 1


@dataclass
class _Fraction:
    """A regular two-level design as linear algebra modulo 2: each factor a combination of the base factors.

    A column of the design is a bit mask over the base factors, and the column of a word is the product
    (XOR) of its letters' columns, so two words are aliased when they have the same column. The arrays
    over the columns say, for each: the letters of the shortest word it is aliased with (``shortest``),
    and how many two-factor interactions it is aliased with (``interactions``).
    """

    factors: list[int]
    #: The base factors, each a word of one letter.
    base: list[int]
    #: Generators of the defining relation, one for each factor that is not a base factor.
    generators: list[int]

    @classmethod
    def of(cls, signs: np.ndarray) -> _Fraction:
        """Read the design from the signs of its non-center runs; the base factors are the first independent ones."""
        # Each factor's runs as the bits of an integer, the first run's level at 0: a product's sign does not matter.
        minus = (signs > 0) != (signs[:1] > 0)
        reduced: dict[int, tuple[int, int]] = {}  # leading run: the pattern, and the base factors it multiplies
        base: list[int] = []
        factors, generators = [], []
        for i, column in enumerate(minus.T):
            pattern, over_base = int.from_bytes(np.packbits(column).tobytes(), "big"), 0
            while pattern and (lead := pattern.bit_length()) in reduced:
                pattern, over_base = pattern ^ reduced[lead][0], over_base ^ reduced[lead][1]
            if pattern:
                reduced[pattern.bit_length()] = (pattern, over_base ^ 1 << len(base))
                over_base = 1 << len(base)
                base.append(1 << i)
            else:
                generators.append(1 << i | sum(word for j, word in enumerate(base) if over_base >> j & 1))
            factors.append(over_base)
        return cls(factors, base, generators)

    @property
    def n_base(self) -> int:
        """The number of base factors: ``2**n_base`` runs in one replicate."""
        return len(self.base)

    def column(self, word: int) -> int:
        """Return the column of a word: 0 for a word of the defining relation."""
        return _tail(word, self.factors)

    @functools.cached_property
    def relation(self) -> list[int] | None:
        """The defining relation, the empty word first, or None past :data:`_MAX_RELATION` words."""
        return _span(self.generators) if 2 ** len(self.generators) <= _MAX_RELATION else None

    @functools.cached_property
    def _short_words(self) -> tuple[np.ndarray, np.ndarray]:
        """The letters of each column's shortest word, and the last letter of one such word."""
        lengths, last = np.full(2**self.n_base, -1), np.full(2**self.n_base, -1)
        lengths[0] = 0
        reached = np.array([0])
        while len(reached):
            longer = []
            for i, factor in enumerate(self.factors):
                new = reached ^ factor
                new = new[lengths[new] < 0]
                lengths[new], last[new] = lengths[reached[0]] + 1, i
                longer.append(new)
            reached = np.concatenate(longer)
        return lengths, last

    @property
    def shortest(self) -> np.ndarray:
        return self._short_words[0]

    @functools.cached_property
    def pairs(self) -> dict[int, list[int]]:
        """The two-factor interactions of each column that holds one."""
        found: dict[int, list[int]] = {}
        for i, j in itertools.combinations(range(len(self.factors)), 2):
            found.setdefault(self.factors[i] ^ self.factors[j], []).append(1 << i | 1 << j)
        return found

    @functools.cached_property
    def interactions(self) -> np.ndarray:
        counts = np.zeros(2**self.n_base, dtype=int)
        for column, words in self.pairs.items():
            counts[column] = len(words)
        return counts

    def representative(self, column: int) -> int:
        """Return the word that names a column: its longest, or its shortest where the relation is too long to list."""
        if self.relation is not None:
            in_base = sum(word for j, word in enumerate(self.base) if column >> j & 1)
            aliased = [in_base ^ d for d in self.relation]
            return min(aliased, key=lambda w: (-w.bit_count(), w))
        word = 0
        while column:
            letter = int(self._short_words[1][column])
            word, column = word | 1 << letter, column ^ self.factors[letter]
        return word

    def aliases(self, word: int) -> list[int]:
        """Return the words aliased with ``word``, by mask; past :data:`_MAX_RELATION`, those of one or two letters."""
        if self.relation is not None:
            return [word ^ d for d in self.relation[1:]]
        column = self.column(word)
        mains = [1 << i for i, factor in enumerate(self.factors) if factor == column]
        return [w for w in (*mains, *self.pairs.get(column, [])) if w != word]


def confounding_blocks(
    design: np.ndarray,
    n_blocks: int,
    names: list[str],
    generators: list[str] | None = None,
    centre: np.ndarray | None = None,
) -> Blocking:
    """Block a regular two-level design by whole replicates, then by confounding interaction words.

    A design of ``r`` replicates in ``n_blocks`` blocks first gives its replicates to ``g`` sets of
    blocks, with ``g`` the greatest common divisor of the two numbers: nothing is confounded when each
    set is one block (three replicates in three blocks). Otherwise each set is split into
    ``n_blocks / g`` blocks by the signs of ``log2(n_blocks / g)`` words, the same words in every set.
    The words are chosen as the module describes, or given as ``generators``: each a word in the
    factors' names (``"ADE"``, or ``"A*D*E"`` when a name is longer than one letter), which split every
    replicate alike. In a fraction each confounded word carries its aliases, which ``Blocking.aliases``
    lists. ``centre`` marks the center runs, as for :func:`is_regular_two_level`.

    Raises
    ------
    NoConfoundingError
        If ``n_blocks / g`` is not a power of 2, or every choice of words confounds a main effect with
        blocks.
    ValueError
        If the given generators are not ``log2(n_blocks)`` independent words of the
        factors, outside the fraction's defining relation, that leave every main effect clear of
        the blocks.
    """
    centre = np.all(design == 0, axis=1) if centre is None else centre
    corners = design[~centre] > 0
    fraction = _Fraction.of(corners)
    n_replicates, n_sets = _sets_of_whole_replicates(corners, n_blocks)
    if generators is not None:
        n_sets = 1
    n_splits = n_blocks // n_sets
    b = n_splits.bit_length() - 1
    if n_blocks < 2 or 2**b != n_splits:
        whole = f" With {n_replicates} replicates, also a divisor of {n_replicates}, alone or times these."
        whole = whole if n_replicates > 1 else ""
        raise NoConfoundingError(
            f"A two-level factorial splits into 2, 4, 8, ... blocks; got n_blocks={n_blocks}.{whole}"
        )
    if generators is not None:
        words = _given_generators(generators, names, b, fraction)
    elif b:
        words = _best_words(fraction, b, 2**fraction.n_base, n_splits)
    else:
        words = []
    labels = np.zeros(len(design), dtype=int)
    for i, mask in enumerate(words):
        labels[~centre] += _parity(corners, mask).astype(int) << i
    labels[~centre] += _replicate_of_each_run(corners) * n_sets // n_replicates * n_splits
    labels[centre] = _center_run_blocks(design[centre], n_blocks)
    contrasts = _span(words)[1:]
    # The other runs leave an effect clear of the blocks, or lose it in full with its column. A center run adds to an
    # effect only where every factor of it is categorical, as a numeric factor is at 0 there.
    lost = {0, *(fraction.column(word) for word in contrasts)}
    categorical = np.flatnonzero(design[centre].any(axis=0))
    partly = _explained_by_blocks(design, labels, categorical, lambda word: fraction.column(word) in lost)
    _warn_of_aliased_interactions(contrasts, fraction, names)
    return Blocking(
        labels=labels + 1,
        method="confounding" if words else "whole_replicates",
        generators=[_word(m, names) for m in words],
        confounded_with=[_word(m, names) for m in contrasts],
        aliases=_alias_chains(contrasts, fraction, names),
        partly_confounded_with={_word(word, names): explained for word, explained in partly.items()},
    )


def _sets_of_whole_replicates(corners: np.ndarray, n_blocks: int) -> tuple[int, int]:
    """Return a regular design's replicates, and the sets of blocks they go to whole: the greatest common divisor."""
    n_replicates = len(corners) // len(np.unique(corners, axis=0))
    return n_replicates, math.gcd(n_replicates, n_blocks)


def _splits_into(cube: np.ndarray, n_blocks: int) -> bool:
    """Whether a composite design's cube, with its center runs, splits into this many blocks by its replicates."""
    corners = cube[~np.all(cube == 0, axis=1)] > 0
    splits = n_blocks // _sets_of_whole_replicates(corners, n_blocks)[1]
    return not splits & (splits - 1)


def _replicate_of_each_run(corners: np.ndarray) -> np.ndarray:
    """Return each run's replicate, from 0: how many runs before it have the same settings."""
    _, setting = np.unique(corners, axis=0, return_inverse=True)
    order = np.argsort(setting.ravel(), kind="stable")
    n_replicates = len(corners) // (int(setting.max()) + 1)
    replicate = np.empty(len(corners), dtype=int)
    replicate[order] = np.arange(len(corners)) % n_replicates
    return replicate


def _center_run_blocks(centers: np.ndarray, n_blocks: int) -> np.ndarray:
    """Share out the center runs, the numbers in two blocks the same or one apart.

    Center runs that are alike go to the blocks in turn. A categorical factor alternates between its levels
    over the center runs, so neighbours then go to one block, where the two levels balance.
    """
    in_turn = np.arange(len(centers)) % n_blocks
    return np.sort(in_turn) if centers.any() else in_turn


def _explained_by_blocks(
    design: np.ndarray,
    labels: np.ndarray,
    columns: np.ndarray,
    no_effect: Callable[[int], bool],
    largest: int | None = None,
) -> dict[int, float]:
    """Return the effects of the factors in ``columns`` that differ between blocks, as words, and by what fraction.

    That is the fraction of the effect's sum of squares, over all the runs, that the blocks explain. The words
    for which ``no_effect`` is true are left out. The effects of more than :data:`_FEW_FACTORS` factors are looked
    at up to the two-factor interactions, as are all of them when ``largest`` is 2.
    """
    sizes = np.bincount(labels)
    found = {}
    for size in range(1, (largest or (len(columns) if len(columns) <= _FEW_FACTORS else 2)) + 1):
        for letters in itertools.combinations(columns.tolist(), size):
            word = sum(1 << j for j in letters)
            effect = np.prod(design[:, letters], axis=1)
            effect = effect - effect.mean()
            total = float(effect @ effect)
            if no_effect(word) or is_negligible(total, len(design)):
                continue
            explained = float((np.bincount(labels, weights=effect) ** 2 / sizes).sum()) / total
            if not is_negligible(explained, 1.0):
                found[word] = explained
    return found


def _lost(design: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Return what the blocks explain of the main effects, and of the two-factor interactions: sums of fractions."""
    explained = _explained_by_blocks(design, labels, np.arange(design.shape[1]), lambda _: False, 2)
    main = sum(fraction for word, fraction in explained.items() if word.bit_count() == 1)
    return main, sum(explained.values()) - main


def _exchange_that_loses_less(
    design: np.ndarray, n_blocks: int, rng: np.random.Generator, by_words: Blocking
) -> Blocking | None:
    """Return the exchange's blocks where they lose less than the blocks of ``by_words``; None where they do not.

    Less is no more of the main effects and less of the two-factor interactions, each as :func:`_lost` sums it.
    Words that lose no two-factor interaction are kept without an exchange.
    """
    main, pairs = _lost(design, by_words.labels - 1)
    if is_negligible(pairs, 1.0):
        return None
    exchanged = exchange_blocks(design, n_blocks, rng)
    main_exchanged, pairs_exchanged = _lost(design, exchanged.labels - 1)
    rounding = relative_tolerance(1.0)
    return exchanged if main_exchanged <= main + rounding and pairs_exchanged < pairs - rounding else None


def two_level_blocks(
    design: np.ndarray,
    n_blocks: int,
    names: list[str],
    rng: np.random.Generator,
    centre: np.ndarray | None = None,
    generators: list[str] | None = None,
) -> Blocking:
    """Block a two-level design: a regular one by :func:`confounding_blocks`, another by :func:`exchange_blocks`.

    A regular design that no words split into so many blocks is refused, but for one with a categorical factor in
    its center runs or of more than :data:`_MOST_FACTORS_REFUSED` factors, which the exchange has always blocked.
    The exchange leaves no effect clear by its construction, so what each one loses to the blocks is worked out.

    Center runs at a categorical factor's levels are runs an exchange can balance a block with, where the words
    share them out. With such runs, and no *generators*, the exchange's blocks are taken where they lose less
    than the words' do (:func:`_exchange_that_loses_less`): two factors, one of them categorical, with four
    center runs in two blocks then lose nothing, where the one word, the interaction, would go to the blocks.

    Raises
    ------
    ValueError
        As the two functions do, or if *generators* are given for a design that is not regular.
    """
    centre = np.all(design == 0, axis=1) if centre is None else centre
    exchanged = None
    if is_regular_two_level(design, centre):
        try:
            if generators is not None or not design[centre].any():
                return confounding_blocks(design, n_blocks, names, generators, centre)
            with warnings.catch_warnings(record=True) as held:  # of the words: raised below if they are kept
                warnings.simplefilter("always")
                by_words = confounding_blocks(design, n_blocks, names, None, centre)
            exchanged = _exchange_that_loses_less(design, n_blocks, rng, by_words)
            if exchanged is None:
                for warning in held:
                    warnings.warn(warning.message, stacklevel=user_stacklevel())
                return by_words
        except NoConfoundingError:
            if generators is not None or (len(names) <= _MOST_FACTORS_REFUSED and not design[centre].any()):
                raise
    elif generators is not None:
        raise ValueError(
            "block_generators confound interaction words with blocks, which needs a regular two-level "
            "factorial; this design is not one."
        )
    blocking = exchanged if exchanged is not None else exchange_blocks(design, n_blocks, rng)
    corners = design[~centre] > 0
    explained = _explained_by_blocks(
        design,
        blocking.labels - 1,
        np.arange(design.shape[1]),
        lambda word: len(set(_parity(corners, word).tolist())) == 1,  # the mean, by the defining relation
    )
    blocking.confounded_with = [_word(m, names) for m, f in explained.items() if is_negligible(1 - f, 1.0)]
    blocking.partly_confounded_with = {
        _word(m, names): f for m, f in explained.items() if not is_negligible(1 - f, 1.0)
    }
    return blocking


def _parity(corners: np.ndarray, word: int) -> np.ndarray:
    """Return, for each run, whether an even number of the word's letters are at -1: where the word is +1."""
    letters = [j for j in range(corners.shape[1]) if word >> j & 1]
    return (~corners[:, letters]).sum(axis=1) % 2 == 0


def _best_words(fraction: _Fraction, b: int, n_runs: int, n_blocks: int) -> list[int]:
    """Return the ``b`` words that split one replicate of ``n_runs`` runs, chosen as the module describes."""
    if b > 1 and _sets_of_blocks(fraction.n_base, b) << b <= _MAX_BLOCK_CONTRASTS:
        # Every set of blocks is scored, so None says there is none, as block_tails then finds too.
        best = _best_set_of_blocks(fraction, b)
        if best is None:
            raise _every_split_confounds(n_runs, n_blocks)
        return best
    clear = np.flatnonzero(fraction.shortest >= 2)
    if b == 1 and len(clear):  # the best column, so its longest word is all that is needed
        order = np.lexsort((-fraction.shortest[clear], fraction.interactions[clear]))
        first = clear[order[0]]
        clear = clear[
            (fraction.shortest[clear] == fraction.shortest[first])
            & (fraction.interactions[clear] == fraction.interactions[first])
        ]
    # The words of one alias class are one column of the fraction, so they split it into the same blocks:
    # take the longest word of each class, and score each set of blocks once.
    named = [(fraction.representative(int(v)), int(v)) for v in clear]
    named.sort(key=lambda pair: (-fraction.shortest[pair[1]], -pair[0].bit_count(), pair[0]))
    words = _best_scored_words(named, b, fraction)
    if words is None:
        # The scored words are not every word when there are many: with no set among them, look for any split.
        pool = [word for word, _ in named]
        return _any_clear_words(pool, n_runs, len(fraction.factors), n_blocks, fraction.generators)
    return words


def _best_scored_words(clear: list[tuple[int, int]], b: int, fraction: _Fraction) -> list[int] | None:
    """Return the best ``b`` words of ``clear`` (one per alias class, longest first), or None when no set is clear.

    ``clear`` pairs each word with its column. Every set of words is scored while they number at most
    :data:`_MAX_GENERATOR_SETS`; past that, only the sets of the first words, so None does not then say that
    no set is clear.
    """
    pool = clear
    while len(pool) > b and _n_choose(len(pool), b) > _MAX_GENERATOR_SETS:
        pool = pool[: max(b, int(len(pool) * 0.8))]
    best, best_key = None, None
    for candidate in itertools.combinations(pool, b):
        contrasts = _span([column for _, column in candidate])[1:]
        if len(contrasts) != 2**b - 1:
            continue  # the words were not independent
        lengths = sorted(fraction.shortest[contrasts].tolist())
        if lengths[0] < 2:
            continue  # a main effect (or the mean) would be confounded with blocks
        interactions = int(fraction.interactions[contrasts].sum())
        key = (interactions, lengths.count(2), [-length for length in lengths])
        if best_key is None or key < best_key:
            best, best_key = [word for word, _ in candidate], key
    return best


def _sets_of_blocks(n_base: int, b: int) -> int:
    """Return how many sets of ``2**b`` blocks a regular design of ``2**n_base`` runs has, main effects clear or not.

    Each set's block contrasts are a ``b``-dimensional subspace of the design's columns over GF(2), so they number
    the Gaussian binomial coefficient: the product over ``i < b`` of ``(2**(n_base - i) - 1) / (2**(i + 1) - 1)``,
    whose partial products are whole.
    """
    if b > n_base:
        return 0
    count = 1
    for i in range(b):
        count = count * (2 ** (n_base - i) - 1) // (2 ** (i + 1) - 1)
    return count


def _best_set_of_blocks(fraction: _Fraction, b: int) -> list[int] | None:
    """Score every set of ``2**b`` blocks of a regular design, and return words that define the best, or None.

    The block contrasts of a set are a ``b``-dimensional subspace of the design's columns, met once each as the
    rows of a matrix in reduced row echelon form over the base factors. Every subspace is scored, so the
    best is found where there are too many sets of words to score: ``b`` words of ``c`` alias classes make
    ``C(c, b)`` sets, and each set of blocks comes from many of them. The best leaves every main effect clear,
    then confounds the fewest two-factor interactions, then has the fewest contrasts whose shortest alias has
    two letters, three letters, and so on (Sun, Wu and Chen 1997), the first met on a tie. None says that every
    set confounds a main effect.

    Each word returned is the longest of its alias class, as the scored words are elsewhere.
    """
    n_base, k = fraction.n_base, len(fraction.factors)
    best, best_counts = None, None
    for pivots in itertools.combinations(range(n_base), b):
        free = [(row, j) for row, pivot in enumerate(pivots) for j in range(pivot + 1, n_base) if j not in pivots]
        # In slices, so the arrays stay small; a later slice must be strictly better, so a tie keeps the first.
        for start in range(0, 2 ** len(free), max(1, _CONTRASTS_AT_ONCE >> b)):
            entries = np.arange(start, min(start + max(1, _CONTRASTS_AT_ONCE >> b), 2 ** len(free)))
            entries = entries[:, None] >> np.arange(len(free)) & 1
            rows = np.tile(np.array([1 << pivot for pivot in pivots]), (len(entries), 1))
            for t, (row, j) in enumerate(free):
                rows[:, row] |= entries[:, t] << j
            contrasts = np.zeros((len(rows), 1), dtype=rows.dtype)
            for row in rows.T:
                contrasts = np.hstack([contrasts, contrasts ^ row[:, None]])
            contrasts = contrasts[:, 1:]
            lengths = fraction.shortest[contrasts]
            confounded = [(lengths == n).sum(axis=1) for n in range(1, k + 1)]
            # Main effects first, then the interactions, and then the contrasts by the length of their shortest word.
            counts = np.stack([confounded[0], fraction.interactions[contrasts].sum(axis=1), *confounded[1:]], axis=1)
            first = np.lexsort(counts.T[::-1])[0]
            if counts[first, 0] == 0 and (best_counts is None or tuple(counts[first]) < best_counts):
                best, best_counts = rows[first], tuple(counts[first])
    return None if best is None else _generators(best, fraction)


def _generators(rows: np.ndarray, fraction: _Fraction) -> list[int]:
    """Return ``len(rows)`` independent words that span the block contrasts ``rows`` span, the longest first.

    Any basis of the contrasts gives the same blocks, so the words are chosen as the scored words are elsewhere: the
    longest shortest alias first, then the longest word, then the smallest mask. Each is the longest of its class.
    """
    span = _span([int(v) for v in rows])[1:]
    word = {v: fraction.representative(v) for v in span}
    picked: list[int] = []
    for v in sorted(span, key=lambda v: (-fraction.shortest[v], -word[v].bit_count(), word[v])):
        if len(picked) < len(rows) and v not in _span(picked):
            picked.append(v)
    return [word[v] for v in picked]


def _warn_of_aliased_interactions(contrasts: list[int], fraction: _Fraction, names: list[str]) -> None:
    """Warn when a fraction aliases a word confounded with blocks with a two-factor interaction.

    The word itself is listed as confounded; its aliases are not, so a resolution V fraction in two
    blocks could lose an interaction to the blocks without a word (Box and Draper 2007, Table 5.14).
    """
    hidden = [
        f"{_word(c, names)} with {_word(pair, names)}"
        for c in contrasts
        for pair in sorted(fraction.pairs.get(fraction.column(c), []), key=lambda pair: c ^ pair)
        if pair != c
    ]
    if hidden:
        msg = (
            f"The blocks are confounded with words that this fraction aliases with two-factor interactions: "
            f"{'; '.join(hidden)}. Those interactions cannot be told apart from the blocks. Give other "
            "block_generators, fewer blocks or a larger fraction to keep them clear."
        )
        warnings.warn(msg, UserWarning, stacklevel=user_stacklevel())


def _alias_chains(contrasts: list[int], fraction: _Fraction, names: list[str]) -> dict[str, list[str]]:
    """Return each block contrast's aliases in a fraction, shortest first; nothing for a full factorial."""
    return {
        _word(c, names): [_word(w, names) for w in sorted(fraction.aliases(c), key=lambda w: (w.bit_count(), w))]
        for c in contrasts
        if fraction.generators
    }


def _word_mask(word: str, names: list[str]) -> int:
    """Return a word of factor names as a bit mask over them: ``"ADE"``, or ``"A*D*E"`` (also ``:``) for long names.

    A name that appears twice cancels, as the product of a column with itself is 1.
    """
    index = {name: i for i, name in enumerate(names)}
    text = word.strip()
    parts = re.split(r"[*:]", text) if re.search(r"[*:]", text) else list(text)
    if not text or any(part not in index for part in parts):
        raise ValueError(
            f"Block generator {word!r} must be a product of the factors {names}: write it as letters "
            '("ADE") when every name is one letter, or join the names with \'*\' ("Temp*Feed").'
        )
    mask = 0
    for part in parts:
        mask ^= 1 << index[part]
    return mask


def _given_generators(generators: list[str], names: list[str], b: int, fraction: _Fraction) -> list[int]:
    """Return the given block generators as masks, refusing a set that cannot block the design."""
    if len(generators) != b:
        raise ValueError(f"{2**b} blocks need {b} block generators, one per halving; got {len(generators)}.")
    words = [_word_mask(word, names) for word in generators]
    contrasts = _span(words)[1:]
    if len(contrasts) != 2**b - 1:
        raise ValueError(f"The block generators {generators} are not independent: one is a product of the others.")
    for word, mask in zip(generators, words, strict=True):
        if not fraction.column(mask):
            raise ValueError(
                f"Block generator {word!r} is constant over the runs (it is in the defining relation), so it "
                "cannot split them into blocks."
            )
    for contrast in contrasts:
        column = fraction.column(contrast)
        main = [1 << i for i, factor in enumerate(fraction.factors) if factor == column]
        if main:
            first = min(main, key=contrast.__xor__)
            raise ValueError(
                f"The block generators {generators} confound the main effect {_word(first, names)} "
                f"with blocks (through {_word(contrast, names)}); choose words that leave every main effect clear."
            )
    return words


def ccd_blocks(design: np.ndarray, axial: np.ndarray, n_blocks: int, names: list[str]) -> Blocking:
    """Block a central composite design: its axial runs in the last block, its cube runs in the others.

    ``axial`` marks the axial runs and the axial portion's center runs. The cube portion
    and its center runs form ``n_blocks - 1`` blocks, whole replicates of the cube first and
    then split by confounding interaction words (:func:`confounding_blocks`).

    Raises
    ------
    ValueError
        If the cube does not split into ``n_blocks - 1`` blocks.
    """
    n_cube_blocks = n_blocks - 1
    if n_cube_blocks < 1 or not _splits_into(design[~axial], n_cube_blocks):
        raise ValueError(
            "A central composite design is blocked as its axial runs plus 1, 2, 4, ... blocks of cube runs, "
            f"so n_blocks must be 2, 3, 5, 9, ...; got n_blocks={n_blocks}. A replicated cube also splits into "
            "blocks of whole replicates: n_replicates=3 allows n_blocks=4."
        )
    labels = np.full(len(design), n_blocks)
    generators: list[str] = []
    confounded: list[str] = []
    if n_cube_blocks > 1:
        cube = confounding_blocks(design[~axial], n_cube_blocks, names)
        labels[~axial] = cube.labels
        generators, confounded = cube.generators, cube.confounded_with
        _warn_on_lost_interactions(design[~axial], cube.labels, names)
    else:
        labels[~axial] = 1
    return Blocking(
        labels=labels,
        method="ccd_portions",
        generators=generators,
        confounded_with=confounded,
        orthogonal=_orthogonal_to_blocks(_model_columns(design, "quadratic"), labels),
    )


def _warn_on_lost_interactions(cube: np.ndarray, labels: np.ndarray, names: list[str]) -> None:
    """Warn when splitting a CCD's cube confounds a two-factor interaction with blocks.

    An interaction is lost when its column is constant within every cube block; a CCD
    is run for the full quadratic model, which then cannot estimate it.
    """
    corners = ~np.all(cube == 0, axis=1)
    lost = []
    for i, j in itertools.combinations(range(cube.shape[1]), 2):
        product = np.sign(cube[corners, i] * cube[corners, j])
        if all(len(np.unique(product[labels[corners] == b])) == 1 for b in np.unique(labels[corners])):
            lost.append(f"{names[i]}:{names[j]}")
    if lost:
        warnings.warn(
            f"Splitting this central composite design's cube into {len(np.unique(labels))} blocks confounds "
            f"{', '.join(lost)} with blocks, so the full quadratic model cannot estimate "
            f"{'it' if len(lost) == 1 else 'them'}. Use fewer blocks, or a larger cube.",
            UserWarning,
            stacklevel=user_stacklevel(),
        )


def squares_orthogonal_to_blocks(design: np.ndarray, labels: np.ndarray, tol: float = 1e-9) -> bool:
    """Whether the blocks are orthogonal to every factor's square."""
    return _orthogonal_to_blocks(design.astype(float) ** 2, labels, tol)


def _orthogonal_to_blocks(columns: np.ndarray, labels: np.ndarray, tol: float = 1e-9) -> bool:
    """Whether the blocks are orthogonal to every column.

    They are when each block holds the same fraction of each column's sum as of
    the runs, so the centered column sums to zero within every block.
    """
    totals = columns.sum(axis=0)
    for block in np.unique(labels):
        inside = labels == block
        fraction = inside.sum() / len(labels)
        if not np.allclose(columns[inside].sum(axis=0), fraction * totals, rtol=tol, atol=tol):
            return False
    return True


def foldover_blocks(
    design: np.ndarray,
    half: int,
    n_blocks: int,
    rng: np.random.Generator | None,
    numeric: np.ndarray | None = None,
    n_copies: int = 1,
) -> Blocking:
    """Block a fold-over design by whole fold-over pairs, and share out its center runs.

    ``design`` is ``n_copies`` copies of ``2 * half`` rows, row ``i`` of a copy the mirror
    image of its row ``i + half`` in every numeric column, and then the center runs, with
    every numeric column at 0. The two are told apart by position, as with one numeric factor
    a pair can have it at 0 too (#1631). ``numeric`` marks the numeric columns (all of them by
    default); the others are two-level categorical factors coded -1 and +1. A pair sums to
    zero in every column that changes sign with the run: each numeric factor's, and each
    fake factor's (a column of the conference matrix left out of the design). Blocks of
    whole pairs are therefore orthogonal to every main effect and to every fake factor,
    so the fake factors' estimate of the error holds no difference between blocks (Jones
    and Nachtsheim 2016).

    The pairs are dealt to the blocks in random order (in their own order without ``rng``),
    so the blocks hold the same number of pairs or differ by one. The center runs are then
    dealt in turn, the smallest block first: each block has one when there are as many
    center runs as blocks, which the squares need to be estimable beside the blocks.

    With categorical columns, see :func:`_foldover_labels_with_categorical`.

    Raises
    ------
    ValueError
        If ``n_blocks`` is below 2 or above the number of pairs.
    """
    numeric = np.ones(design.shape[1], dtype=bool) if numeric is None else np.asarray(numeric, dtype=bool)
    is_center = np.arange(len(design)) >= n_copies * 2 * half
    assert not design[is_center][:, numeric].any(), "a center run has every numeric column at 0"
    pairs = np.flatnonzero(~is_center).reshape(-1, 2, half)
    first, second = pairs[:, 0, :].ravel(), pairs[:, 1, :].ravel()
    assert np.array_equal(design[first][:, numeric], -design[second][:, numeric]), "a fold-over pair mirrors"
    if not 2 <= n_blocks <= len(first):
        raise ValueError(
            f"n_blocks must be between 2 and the {len(first)} fold-over pairs of the design; got {n_blocks}."
        )
    order = np.arange(len(first)) if rng is None else rng.permutation(len(first))
    if not numeric.all():
        labels = _foldover_labels_with_categorical(design, first[order], second[order], is_center, numeric, n_blocks)
        return Blocking(labels=labels + 1, method="foldover_pairs", model="main_effects")
    labels = np.empty(len(design), dtype=int)
    labels[first[order]] = labels[second[order]] = np.arange(len(first)) % n_blocks
    smallest_first = np.argsort(np.bincount(labels[~is_center], minlength=n_blocks), kind="stable")
    labels[is_center] = smallest_first[np.arange(int(is_center.sum())) % n_blocks]
    return Blocking(labels=labels + 1, method="foldover_pairs", model="main_effects")


def _foldover_labels_with_categorical(
    design: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    is_center: np.ndarray,
    numeric: np.ndarray,
    n_blocks: int,
) -> np.ndarray:
    """Return 0-based block labels for a fold-over design with two-level categorical factors (#1599).

    A categorical column does not cancel in every unit: the center runs set it to -1 or +1, and
    the ORTH-augment method sets both zeros of its pair to +1. Those units are split into the
    smallest sets that sum to zero in every column, and each set goes to one block, the
    smallest first, so every block is orthogonal to every main effect. The mirrored pairs follow,
    each to the smallest block, those whose zero is in a categorical or fake column first and
    to the blocks with no center run: such a block keeps every square estimable only with one.
    """
    sums = design[first] + design[second]
    mirror = ~sums.any(axis=1)
    units = [[a, b] for a, b in zip(first[~mirror], second[~mirror], strict=True)]
    units += [[row] for row in np.flatnonzero(is_center)]
    labels = np.full(len(design), -1)
    size = np.zeros(n_blocks, dtype=int)
    for group in _zero_sum_groups([design[unit].sum(axis=0) for unit in units]):
        rows = [row for i in group for row in units[i]]
        block = int(np.argmin(size))
        labels[rows] = block
        size[block] += len(rows)
    covered = size > 0  # a block with a center run, or with a pair whose zero is not a numeric factor's
    zero_elsewhere = mirror & design[first][:, numeric].all(axis=1)
    for picks, to_uncovered in ((zero_elsewhere, True), (mirror & ~zero_elsewhere, False)):
        for a, b in zip(first[picks], second[picks], strict=True):
            block = int(np.lexsort((size, covered))[0] if to_uncovered else np.argmin(size))
            labels[[a, b]] = block
            size[block] += 2
            covered[block] = True
    return labels


def _zero_sum_groups(vectors: list[np.ndarray]) -> list[list[int]]:
    """Split vectors into the smallest sets that each sum to zero; any left over form one more set.

    shortcut: sets of more than four are not searched for, so their units share one block;
    search further if a construction ever needs it.
    """
    left, groups, size = list(range(len(vectors))), [], 1
    while left and size <= min(4, len(left)):
        found = next(
            (s for s in itertools.combinations(left, size) if np.allclose(np.sum([vectors[i] for i in s], axis=0), 0)),
            None,
        )
        if found is None:
            size += 1
            continue
        groups.append(list(found))
        left = [i for i in left if i not in found]
    return groups + ([left] if left else [])


def foldover_center_pairs(design: np.ndarray, half: int, n_blocks: int, numeric: np.ndarray, n_copies: int = 1) -> int:
    """Count the mirrored pairs of center runs a fold-over design with categorical factors needs in blocks.

    The fewest pairs, each with the categorical factors at -1 and at +1 as ``add_center_points``
    makes them, for every main effect and every numeric factor's square to be estimable beside
    the blocks of :func:`foldover_blocks`. ``design`` is the design before center runs are
    added, laid out as :func:`foldover_blocks` takes it. The count does not depend on the order
    the pairs are dealt in, so neither does the size of the design.
    """
    for n_pairs in range(n_blocks + 1):
        added = np.zeros((2 * n_pairs, design.shape[1]))
        added[:, ~numeric] = np.tile([[-1.0], [1.0]], (n_pairs, 1))
        runs = np.vstack([design, added])
        labels = foldover_blocks(runs, half, n_blocks, None, numeric, n_copies).labels - 1
        if _estimable(np.hstack([runs, runs[:, numeric] ** 2]), labels, n_blocks):
            return n_pairs
    return 0


def _n_choose(n: int, r: int) -> int:
    from math import comb  # noqa: PLC0415

    return comb(n, r)


def _model_columns(design: np.ndarray, model: str) -> np.ndarray:
    """Return main effects, plus two-factor interactions, plus squares of columns with more than two levels."""
    columns = [design]
    k = design.shape[1]
    if model in ("interactions", "quadratic"):
        columns += [design[:, [i]] * design[:, [j]] for i, j in itertools.combinations(range(k), 2)]
    if model == "quadratic":
        columns += [design[:, [j]] ** 2 for j in range(k) if len(np.unique(design[:, j])) > 2]
    return np.hstack(columns)


def _centred_within_blocks(x: np.ndarray, labels: np.ndarray, n_blocks: int) -> np.ndarray:
    """Return ``x`` with each column centered within each block: what is left once each block has its own mean."""
    member = labels[:, None] == np.arange(n_blocks)
    means = (member.T @ x) / np.maximum(member.sum(axis=0), 1)[:, None]  # an empty block has no mean to take
    return x - means[labels]


def _within_block_information(x: np.ndarray, labels: np.ndarray, n_blocks: int) -> float:
    """``log det(Xc'Xc)``, with each column of ``x`` centered within each block."""
    centred = _centred_within_blocks(x, labels, n_blocks)
    sign, logdet = np.linalg.slogdet(centred.T @ centred)
    return float(logdet) if sign > 0 else -np.inf


def _estimable(x: np.ndarray, labels: np.ndarray, n_blocks: int) -> bool:
    """Whether every column of ``x`` can be estimated once each block has its own mean."""
    return int(np.linalg.matrix_rank(_centred_within_blocks(x, labels, n_blocks))) == x.shape[1]


def _swap_gains(x: np.ndarray, labels: np.ndarray, n_blocks: int, run: int, others: np.ndarray) -> np.ndarray:
    """Return the change in ``log det(Xc'Xc)`` from swapping the blocks of ``run`` and of each of ``others``.

    A swap of runs i and j in blocks a and b changes two block sums only, ``S_a`` by
    ``d = x_j - x_i`` and ``S_b`` by ``-d``, so ``Xc'Xc = X'X - sum_c S_c S_c' / n_c`` changes
    by ``U W U'`` with ``U = [S_a, S_b, d]``. By Sylvester's identity its determinant changes by
    the factor ``det(I + W U' C^-1 U)``, a 3 x 3 determinant: one inverse scores every swap.
    The runs of ``others`` are in other blocks than ``run``, and ``Xc'Xc`` is nonsingular.
    """
    member = labels[:, None] == np.arange(n_blocks)
    sizes = member.sum(axis=0)
    sums = member.T @ x
    centred = x - (sums / sizes[:, None])[labels]
    c_inv = np.linalg.inv(centred.T @ centred)
    across = sums @ c_inv @ sums.T  # S_c' C^-1 S_e for every pair of blocks
    to_sums = x @ (c_inv @ sums.T)  # x_j' C^-1 S_c for every run and block
    xq = x @ c_inv
    a, b = labels[run], labels[others]
    k = np.empty((len(others), 3, 3))
    k[:, 0, 0], k[:, 1, 1], k[:, 0, 1] = across[a, a], across[b, b], across[a, b]
    k[:, 0, 2] = to_sums[others, a] - to_sums[run, a]
    k[:, 1, 2] = to_sums[others, b] - to_sums[run, b]
    q_others = np.einsum("ij,ij->i", xq[others], x[others])
    k[:, 2, 2] = q_others - 2 * xq[others] @ x[run] + xq[run] @ x[run]
    k[:, 1, 0], k[:, 2, 0], k[:, 2, 1] = k[:, 0, 1], k[:, 0, 2], k[:, 1, 2]
    w = np.zeros((len(others), 3, 3))
    w[:, 0, 2] = w[:, 2, 0] = -1.0 / sizes[a]
    w[:, 1, 2] = w[:, 2, 1] = 1.0 / sizes[b]
    w[:, 2, 2] = -1.0 / sizes[a] - 1.0 / sizes[b]
    factor = np.linalg.det(np.eye(3) + w @ k)
    gains = np.full(len(others), -np.inf)
    gains[factor > 0] = np.log(factor[factor > 0])
    return gains


def _first_gain(x: np.ndarray, labels: np.ndarray, n_blocks: int, run: int, start: int, value: float) -> int | None:
    """Return the first run from ``start`` on whose swap with ``run`` raises the within-block information, or None.

    The swaps are screened together (:func:`_swap_gains`), and those that may gain are scored
    afresh in order, so the swap kept is the one scoring each swap afresh would keep. Until the
    centred columns are well conditioned (``_SCREEN_CONDITION``) the inverse cannot be trusted,
    and each swap is scored afresh.
    """
    others = np.arange(start, len(labels))
    others = others[labels[others] != labels[run]]
    centred = _centred_within_blocks(x, labels, n_blocks)
    if np.isfinite(value) and np.linalg.cond(centred) < _SCREEN_CONDITION:
        others = others[_swap_gains(x, labels, n_blocks, run, others) > _SCREEN_MARGIN]
    for other in others:
        labels[run], labels[other] = labels[other], labels[run]
        gained = _within_block_information(x, labels, n_blocks) > value + _EXCHANGE_GAIN
        labels[run], labels[other] = labels[other], labels[run]
        if gained:
            return int(other)
    return None


def _climb(x: np.ndarray, labels: np.ndarray, n_blocks: int) -> tuple[np.ndarray, float]:
    """Swap the blocks of two runs while that raises the within-block information; return the labels and its value.

    The pairs of runs are taken in order, and a swap is kept as soon as it gains (:func:`_first_gain`).
    """
    value = _within_block_information(x, labels, n_blocks)
    for _ in range(_EXCHANGE_PASSES):
        improved = False
        for run in range(len(labels) - 1):
            start = run + 1
            while (other := _first_gain(x, labels, n_blocks, run, start, value)) is not None:
                labels[run], labels[other] = labels[other], labels[run]
                value, improved, start = _within_block_information(x, labels, n_blocks), True, other + 1
        if not improved:
            break
    return labels, value


def exchange_blocks(design: np.ndarray, n_blocks: int, rng: np.random.Generator) -> Blocking:
    """Block any design into ``n_blocks`` near-equal blocks by pairwise label swaps.

    The model is the largest of quadratic, interactions and main effects that the
    blocked design can still estimate. A model the design cannot estimate even in one
    block is passed over: every split would leave it singular, and its determinant
    would be rounding error, so the split it picked would differ between platforms.
    For the same reason a start replaces an earlier one only when it is better by more
    than rounding.

    Raises
    ------
    ValueError
        If ``n_blocks`` is below 2 or above half the runs, or the main effects cannot
        be estimated with a separate mean in every block.
    """
    n = len(design)
    if not 2 <= n_blocks <= n // 2:
        raise ValueError(f"n_blocks must be between 2 and half the {n} runs; got {n_blocks}.")
    balanced = np.arange(n) % n_blocks
    one_block = np.zeros(n, dtype=int)
    for model in ("quadratic", "interactions", "main_effects"):
        x = _model_columns(design, model)
        if x.shape[1] + n_blocks > n or not _estimable(x, one_block, 1):
            continue
        best_labels, best_value = None, -np.inf
        for _ in range(_EXCHANGE_STARTS):
            labels, value = _climb(x, rng.permutation(balanced), n_blocks)
            if value > best_value + _EXCHANGE_GAIN:
                best_labels, best_value = labels, value
        if best_labels is not None and _estimable(x, best_labels, n_blocks):
            return Blocking(labels=best_labels + 1, method="exchange", model=model)
    raise ValueError(
        f"The main effects cannot be estimated once each of {n_blocks} blocks has its own mean; use fewer blocks."
    )
