# (c) Kevin Dunn, 2010-2026. MIT License.

"""The fractional-factorial trade-off: runs against factors.

The central question when screening many factors is how few runs you can get
away with, and what you pay for that saving. This module answers it in two
ways, mirroring the R ``pid`` package:

* :func:`get_trade_off_table_entry` reports, for one (runs, factors) pair, the design's
  resolution, its generators, its defining relation, and which effects end up
  aliased with which.
* :func:`trade_off_table` prints the whole grid at once, the Python
  counterpart of the trade-off table figure in the course notes.

Unlike the R version, which looks designs up in the ``FrF2`` catalog, the
generators here are derived by a **minimum-aberration search**: for a given
number of runs and factors, every admissible set of generators is scored on
its word-length pattern and the best is kept. The search reproduces the table
in the course notes exactly, and extends past its printed edge.

Also see
--------
process_improve.experiments.designs.generate_design : builds the design matrix.
process_improve.experiments.evaluate.evaluate_design : evaluates one you have.
"""

from __future__ import annotations

import functools
import itertools
import math
import operator
from dataclasses import dataclass, field
from functools import lru_cache
from string import ascii_lowercase, ascii_uppercase
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Sequence

from process_improve.experiments._blocking import _word_mask, block_tails
from process_improve.experiments.designs_screening import _MAX_LISTED_WORDS, _MIN_ABERRATION
from process_improve.experiments.evaluate import (
    _defining_relation_from_generators,
    _multiply_words,
    _word_to_str,
)

_ROMAN = {3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII", 9: "IX", 10: "X"}

# "I" is the identity column in a defining relation, so it is never a factor name. After Z come the lower-case
# letters, as FrF2 names factors, so 50 factors have single-letter names.
_FACTOR_NAMES = tuple(letter for letter in ascii_uppercase + ascii_lowercase if letter not in "Ii")

# Above this many candidate generator sets the exhaustive minimum-aberration
# search stops being interactive, so it refuses rather than hanging.
_MAX_CANDIDATE_SETS = 500_000

# The most generator sets scored at once, times the number of codewords: bounds the memory of one step.
_SCORED_AT_ONCE = 4_000_000

# Past the limit above, the fractions that split into blocks are searched by branch and bound (_AberrationSearch), up
# to 7 base factors (128 runs): past them a partial set costs too much, in codewords and relabelings, for the search
# to finish within its work limit. The work limit is about two and a half seconds; each partial set of generators
# costs 300 units, plus one per codeword and one per relabeling it is checked against.
_MAX_SEARCHED_BASE = 7
_SEARCH_WORK = 60_000_000


@dataclass
class TradeOffTableEntry:
    """What you get, and what you give up, at a given (runs, factors) pair.

    Attributes
    ----------
    n_runs : int
        Number of experiments in the design.
    n_factors : int
        Number of factors studied.
    n_generators : int
        The ``p`` in ``2^(k-p)``: how many factors are added on top of the
        ``k - p`` base factors. Zero for a full factorial.
    resolution : int or None
        Design resolution as an integer (3, 4, 5, ...), or ``None`` for a full
        factorial, which has no defining relation and so no resolution.
    roman : str or None
        The same resolution in roman numerals (``"III"``, ``"IV"``, ...), the
        way it is written as a subscript on ``2^(k-p)``.
    generators : list[str]
        Generators, e.g. ``["D=AB", "E=AC"]``. Empty for a full factorial.
        Every generator may be used with either sign; ``D=-AB`` gives the
        complementary fraction, which is equally valid.
    defining_relation : list[str]
        The full defining relation, e.g. ``["I=ABD", "I=ACE", "I=BCDE"]``.
        Empty for a full factorial, and for a design of more than ten
        generators, whose ``2^p - 1`` words are too many to list.
    aliases : list[str]
        Alias chains for the main effects and the two-factor interactions,
        e.g. ``"A = BD + CE + ..."``. Empty when the defining relation is.
    n_replicates : int
        How many times the full factorial fits into the run budget. ``1`` in
        the usual case; ``2`` means the budget pays for the full factorial
        twice over, and so on.
    label : str
        Compact description of the design, e.g. ``"2^(5-2) III"``,
        ``"2^3 (full)"`` or ``"2^3 (twice)"``.
    """

    n_runs: int
    n_factors: int
    n_generators: int
    resolution: int | None
    roman: str | None
    generators: list[str] = field(default_factory=list)
    defining_relation: list[str] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)
    n_replicates: int = 1
    label: str = ""


def _factor_names(k: int) -> list[str]:
    """Return the first *k* single-letter factor names: ``A`` to ``Z``, then ``a`` to ``z``, without ``I`` and ``i``."""
    if k > len(_FACTOR_NAMES):
        raise ValueError(f"At most {len(_FACTOR_NAMES)} factors can be given single-letter names; {k} were requested.")
    return list(_FACTOR_NAMES[:k])


def _candidate_words(n_base: int) -> list[str]:
    """Every interaction of two or more of the *n_base* base factors.

    These are the columns of the base factorial that an extra factor can be
    assigned to. Sorted by word length, then alphabetically, so that ties in
    aberration are broken deterministically and in favor of the shorter,
    more conventional generator.
    """
    base = _factor_names(n_base)
    words = ["".join(combo) for r in range(2, n_base + 1) for combo in itertools.combinations(base, r)]
    return sorted(words, key=lambda w: (len(w), w))


def _word_length_pattern(generators: tuple[str, ...], factor_names: list[str], k: int) -> tuple[int, ...]:
    """Word-length pattern ``(A3, A4, ...)`` of the defining relation.

    ``Ai`` counts the defining words of length ``i``. Comparing these tuples
    lexicographically is exactly the minimum-aberration criterion: fewer short
    words is better, and the first difference decides. Since the shortest word
    sets the resolution, the smallest pattern also has the highest resolution.
    """
    words = _defining_relation_from_generators(list(generators), factor_names)
    counts = [0] * (k + 2)
    for word in words:
        counts[len(word)] += 1
    return tuple(counts[3:])


class SearchLimitError(ValueError):
    """The design exists, but finding its minimum-aberration generators would take too long."""


class TooManyFactorsError(ValueError):
    """No design exists: a two-level design of ``n`` runs has room for ``n - 1`` factors."""


@lru_cache(maxsize=256)
def minimum_aberration_generators(n_runs: int, n_factors: int) -> tuple[str, ...]:
    """Find the minimum-aberration generators for a ``2^(k-p)`` design.

    Every way of assigning the ``p`` extra factors to interaction columns of
    the base factorial is enumerated, scored by its word-length pattern, and
    the best-scoring one is returned. Ties are broken in favor of the
    generator set that comes first by word length and then alphabetically.

    Parameters
    ----------
    n_runs : int
        Number of runs; must be a power of two.
    n_factors : int
        Number of factors, greater than ``log2(n_runs)``.

    Returns
    -------
    tuple[str, ...]
        Generators such as ``("D=AB", "E=AC")``.

    Raises
    ------
    ValueError
        If *n_runs* is not a power of two, if the design is not fractional
        (``n_factors <= log2(n_runs)``), if there are too few interaction columns
        to hold the extra factors.
    SearchLimitError
        A subclass of ``ValueError``: the design exists, but the search space
        is too large to enumerate and the design is not in the tabulated
        minimum-aberration catalog.

    Examples
    --------
    >>> minimum_aberration_generators(8, 5)
    ('D=AB', 'E=AC')
    >>> minimum_aberration_generators(16, 5)
    ('E=ABCD',)

    Notes
    -----
    A minimum-aberration design is unique only up to relabeling the factors,
    so a textbook may print a different but equivalent set of generators.
    """
    n_base = _check_runs(n_runs)
    n_extra = n_factors - n_base
    if n_extra <= 0:
        raise ValueError(
            f"{n_factors} factors in {n_runs} runs is not a fractional factorial: "
            f"{n_runs} runs accommodate a full 2^{n_base} factorial."
        )

    _refuse_too_many_factors(n_runs, n_factors)
    candidates = _candidate_words(n_base)

    n_sets = math.comb(len(candidates), n_extra)
    if n_sets > _MAX_CANDIDATE_SETS:
        # The standard minimum-aberration catalog, checked by exhaustive search, covers
        # up to 11 factors and uses the same letters (A, B, ..., H, J, K, L).
        tabulated = _MIN_ABERRATION.get(n_factors, {}).get(n_runs)
        if tabulated is not None:
            return tabulated
        raise SearchLimitError(
            f"The design exists ({n_factors} factors fit into {n_runs} runs), but the minimum-aberration "
            f"search for it would have to score {n_sets:,} generator sets, above the limit of "
            f"{_MAX_CANDIDATE_SETS:,}, and it is not in the tabulated catalog. Supply the generators "
            "yourself, via the `generators` argument of `generate_design`."
        )

    return _search_minimum_aberration(n_base, n_factors)


def _refuse_too_many_factors(n_runs: int, n_factors: int) -> None:
    if n_factors >= n_runs:
        raise TooManyFactorsError(
            f"{n_runs} runs cannot accommodate {n_factors} factors: only {n_runs - 1} factors fit into {n_runs} runs."
        )


def _least_aberrant_if_it_splits(n_runs: int, n_factors: int, r: int) -> tuple[str, ...] | None:
    """Return the least aberrant fraction of all if it splits into ``2**r`` blocks, else None.

    It is then also the least aberrant of the fractions that split, as it is among them (#1593). None too when that
    fraction cannot be found: past the search limit, or past the single-letter names.
    """
    if n_factors > len(_FACTOR_NAMES):
        return None
    try:
        unblocked = minimum_aberration_generators(n_runs, n_factors)
    except SearchLimitError:
        return None
    relation = [_word_mask(generator.replace("=", ""), _factor_names(n_factors)) for generator in unblocked]
    return unblocked if block_tails(n_factors, r, relation) is not None else None


@lru_cache(maxsize=256)
def blocked_minimum_aberration_generators(n_runs: int, n_factors: int, n_blocks: int) -> tuple[str, ...]:
    """Find the generators of least aberration among the ``2^(k-p)`` designs that split into ``n_blocks`` blocks.

    A design of ``2^m`` runs splits into ``2^b`` blocks, with no main effect confounded with them, when
    ``2^b - 1`` of its columns hold no factor and are closed under multiplication: the block contrasts. Those
    are the words on which ``r = m - b`` sums of base factors (modulo 2) all vanish. Up to the order of the base
    factors, the first ``r`` of them each appear in one sum of their own, and each of the other ``b`` in a
    set of the sums that is not empty. For each such choice, an extra factor can take any word on which the
    sums do not all vanish, and the minimum-aberration search of :func:`minimum_aberration_generators` runs
    over those words. The best fraction over the choices is returned, the first of them when several tie.
    When they hold more than ``_MAX_CANDIDATE_SETS`` sets of generators, the least aberrant fraction of all
    (:func:`minimum_aberration_generators`) is returned if it splits so, as it is then also the least aberrant
    of those that do. Otherwise, up to 128 runs, a branch and bound (``_AberrationSearch``) finds the same
    fraction as scoring every set would, within a work limit of about two and a half seconds.

    The fraction is chosen for its aberration alone. The words to confound with blocks are then chosen
    within it, as for any fraction (:func:`~process_improve.experiments._blocking.confounding_blocks`).

    Parameters
    ----------
    n_runs : int
        Number of runs; must be a power of two.
    n_factors : int
        Number of factors, greater than ``log2(n_runs)``.
    n_blocks : int
        Number of blocks, a power of two.

    Returns
    -------
    tuple[str, ...]
        Generators such as ``("E=ABC",)``.

    Raises
    ------
    ValueError
        If *n_runs* or *n_blocks* is not a power of two, if the design is not fractional, or if no fraction
        splits so: the block contrasts take ``n_blocks - 1`` columns, which leaves ``n_runs - n_blocks`` for
        the factors.
    SearchLimitError
        A subclass of ``ValueError``: such fractions exist, but there are too many to score, the least
        aberrant fraction of all does not split so, and the branch and bound cannot finish within its work limit
        (always past 128 runs).

    Examples
    --------
    Five factors in 16 runs are a resolution V design, which does not split into 8 blocks of 2 runs.
    The resolution IV fraction does:

    >>> minimum_aberration_generators(16, 5)
    ('E=ABCD',)
    >>> blocked_minimum_aberration_generators(16, 5, 8)
    ('E=ABC',)
    """
    n_base = _check_runs(n_runs)
    n_extra = n_factors - n_base
    if n_extra <= 0:
        raise ValueError(f"{n_factors} factors in {n_runs} runs is not a fractional factorial.")
    if n_blocks < 2 or n_blocks & (n_blocks - 1):
        raise ValueError(f"A two-level factorial splits into 2, 4, 8, ... blocks; got n_blocks={n_blocks}.")
    if n_factors > n_runs - n_blocks:
        raise ValueError(
            f"No fraction of {n_factors} factors in {n_runs} runs splits into {n_blocks} blocks without confounding "
            f"a main effect with blocks: the blocks take {n_blocks - 1} of the {n_runs - 1} columns, which leaves "
            f"{n_runs - n_blocks} for the factors. Use fewer blocks or a larger design."
        )
    b = n_blocks.bit_length() - 1
    r = n_base - b
    letters = _factor_names(n_base)
    words = _candidate_words(n_base)
    choices = []  # each leaves n_runs - n_blocks words clear, the base factors among them: enough for the factors
    for sums in itertools.combinations_with_replacement(range(1, 2**r), b):
        tails = [*(1 << i for i in range(r)), *sums]
        of_letter = dict(zip(letters, tails, strict=True))
        clear = tuple(word for word in words if functools.reduce(operator.xor, (of_letter[c] for c in word)))
        # base factors of equal tails can be relabeled among themselves: the words left clear stay clear
        classes = tuple(tuple(i for i, t in enumerate(tails) if t == tail) for tail in dict.fromkeys(tails))
        choices.append((clear, classes))
    n_sets = sum(math.comb(len(clear), n_extra) for clear, _ in choices)
    # shortcut: fractions that tie on aberration are not compared by the blocks they allow; upgrade when a
    # case is found where two such fractions differ in the interactions their best blocks confound.
    if n_sets <= _MAX_CANDIDATE_SETS:
        found = [_search_minimum_aberration(n_base, n_factors, list(clear)) for clear, _ in choices]
        return min(found, key=lambda generators: _word_counts(n_base, generators))
    if (unblocked := _least_aberrant_if_it_splits(n_runs, n_factors, r)) is not None:
        return unblocked
    searched = _blocked_branch_and_bound(n_base, n_factors, tuple(choices))
    if searched is None:
        raise SearchLimitError(
            f"Fractions of {n_factors} factors in {n_runs} runs that split into {n_blocks} blocks exist, but the "
            f"search for the best of them cannot compare their {n_sets:,} generator sets within its work limit. "
            "Supply the generators and the block generators yourself, via the `generators` and `block_generators` "
            "arguments of `generate_design`."
        )
    return searched


def _krawtchouk(n_factors: int) -> np.ndarray:
    """Return ``K[w, j]``, the Krawtchouk polynomial of degree ``j`` at ``w`` for length ``n_factors``.

    ``K[w, j]`` is the sum over ``i`` of ``(-1)**i * C(w, i) * C(n_factors - w, j - i)``.
    """
    return np.array(
        [
            [
                sum((-1) ** i * math.comb(w, i) * math.comb(n_factors - w, j - i) for i in range(min(w, j) + 1))
                for j in range(n_factors + 1)
            ]
            for w in range(n_factors + 1)
        ],
        dtype=np.int64,
    )


def _word_counts(n_base: int, generators: Sequence[str]) -> list[int]:
    """Return the number of defining words of each length ``0, 1, ..., k`` of a ``2^(k-p)`` design.

    Counted from the ``2**n_base`` weights of the code its columns span, by the MacWilliams identities (see
    :func:`_search_minimum_aberration`), so a defining relation of millions of words is never listed.
    """
    letters = _factor_names(n_base)
    masks = [1 << i for i in range(n_base)] + [sum(1 << letters.index(c) for c in g.split("=")[1]) for g in generators]
    kraw = _krawtchouk(len(masks))
    weights = [sum((u & m).bit_count() & 1 for m in masks) for u in range(2**n_base)]
    return [sum(int(kraw[w, j]) for w in weights) >> n_base for j in range(len(masks) + 1)]


def _search_minimum_aberration(n_base: int, n_factors: int, candidates: list[str] | None = None) -> tuple[str, ...]:
    """Score every generator set of ``2^(k-p)`` with ``k = n_factors`` and ``k - p = n_base``; return the best.

    The extra factors take their words from ``candidates``, or from every interaction of the base factors.

    The columns of the design are vectors of ``n_base`` bits, one per base factor, and its defining words are the
    words of the dual of the code they span. By the MacWilliams identities the number of words of each length
    follows from the ``2**n_base`` weights of that code: for each vector ``u``, the number ``w`` of columns with
    an odd number of bits in common with it. Words of length ``j`` number ``sum(K[w, j]) / 2**n_base``, over the
    ``u`` (see :func:`_krawtchouk`). A set is then scored from ``2**n_base`` weights, not from its ``2**p`` words,
    which makes a search of millions of sets take seconds. The sets are scored in the order of
    ``itertools.combinations`` over :func:`_candidate_words`, and the first set with the smallest word-length
    pattern is kept, so ties go to the shorter, alphabetically earlier generators.
    """
    candidates = _candidate_words(n_base) if candidates is None else candidates
    letters = _factor_names(n_base)
    n_extra = n_factors - n_base
    vectors = np.arange(1, 2**n_base)
    masks = [sum(1 << letters.index(c) for c in word) for word in candidates]
    odd = np.array([[(u & m).bit_count() & 1 for m in masks] for u in vectors.tolist()], dtype=np.int16)
    base_weight = np.array([u.bit_count() for u in vectors.tolist()], dtype=np.int16)  # each base factor's column
    kraw = _krawtchouk(n_factors)
    lengths = range(3, n_factors + 1)
    at_once = max(1, _SCORED_AT_ONCE // (len(vectors) * n_extra))

    best: tuple[tuple[int, ...], int] | None = None
    combos = itertools.combinations(range(len(candidates)), n_extra)
    start = 0
    while (chunk := np.array(list(itertools.islice(combos, at_once)), dtype=np.int16)).size:
        weights = base_weight[:, None] + odd[:, chunk].sum(axis=2)  # (codewords, sets)
        kept = np.arange(len(chunk))
        pattern = []
        for j in lengths:  # lexicographic: keep the sets with the fewest words of each length in turn
            counts = kraw[weights[:, kept], j].sum(axis=0)
            fewest = counts.min()
            pattern.append(int(fewest + kraw[0, j]) >> n_base)
            kept = kept[counts == fewest]
        if best is None or tuple(pattern) < best[0]:
            best = (tuple(pattern), start + int(kept[0]))
        start += len(chunk)

    chosen = next(itertools.islice(itertools.combinations(candidates, n_extra), best[1], None))  # type: ignore[index]
    return tuple(f"{name}={word}" for name, word in zip(_factor_names(n_factors)[n_base:], chosen, strict=True))


@lru_cache(maxsize=64)
def _blocked_branch_and_bound(
    n_base: int, n_factors: int, choices: tuple[tuple[tuple[str, ...], tuple[tuple[int, ...], ...]], ...]
) -> tuple[str, ...] | None:
    """Return the least aberrant generators over the *choices* of block tails, or None when the search cannot finish.

    Each choice holds the words left clear and the classes of base factors with equal tails (see
    :func:`blocked_minimum_aberration_generators`). One search runs across them, so the first least aberrant set of
    the first choice that holds one is kept, as scoring every set does. None past ``_MAX_SEARCHED_BASE`` base
    factors, past the single-letter names, and when the search reaches its work limit; cached, None too, as a
    refusal takes the whole limit.
    """
    if n_base > _MAX_SEARCHED_BASE or n_factors > len(_FACTOR_NAMES):
        return None
    search = _AberrationSearch(n_base, n_factors)
    try:
        for clear, classes in choices:
            search.run(list(clear), [list(letters) for letters in classes])
    except SearchLimitError:
        return None
    return search.generators()


def _relabelings(masks: np.ndarray, n_base: int, classes: list[list[int]]) -> np.ndarray:
    """Return, for relabelings of the base factors within *classes*, the index of the word each candidate becomes.

    Row ``g`` holds, for each candidate word (a bit mask of base factors), the index in *masks* of its image under
    relabeling ``g``. The identity is left out: up to ``_MAX_SEARCHED_BASE`` base factors there are at most
    ``7! - 1`` others.
    """
    index = np.full(2**n_base, -1)
    index[masks] = np.arange(len(masks))
    images = []
    every = itertools.product(*(itertools.permutations(letters) for letters in classes))
    for parts in itertools.islice(every, 1, None):  # the first is the identity
        image = np.arange(n_base)
        for letters, moved in zip(classes, parts, strict=True):
            image[letters] = moved
        images.append(1 << image)
    bits = (masks[:, None] >> np.arange(n_base)) & 1
    return index[(bits @ np.array(images, dtype=np.int64).reshape(-1, n_base).T).T]


class _AberrationSearch:
    """Branch and bound over generator sets, in the order of ``itertools.combinations``, keeping the least aberrant.

    The columns of a ``2^(k-p)`` design are vectors of ``n_base`` bits, one per base factor, and its defining words
    are the words of the dual of the code they span. By the MacWilliams identities the number of words of each
    length follows from the ``2**n_base`` weights of that code: for each vector ``u``, the number ``w`` of columns
    with an odd number of bits in common with it. Words of length ``j`` number ``sum(K[w, j]) / 2**n_base``, over
    the ``u`` (see :func:`_krawtchouk`), so a set is scored from ``2**n_base`` weights, not from its ``2**p`` words.

    A set is built one word at a time, in the order of the candidates. The words of a partial set are words of
    every set that completes it, so its word-length pattern is a lower bound, length by length, of theirs: a
    partial set whose pattern is no smaller than the best found so far is not completed. Relabeling the base
    factors maps a set onto one with the same pattern, so a partial set is not completed either when a relabeling
    maps it onto a set that comes earlier in order. Neither cut removes the first least aberrant set: each
    relabeling of it, and of each of its first parts, comes later. The search keeps that set, so ties go to the
    shorter, alphabetically earlier generators. Calls to :meth:`run` share the best set so far and the work limit,
    and raise ``SearchLimitError`` when the work runs out.
    """

    def __init__(self, n_base: int, n_factors: int) -> None:
        self.n_base = n_base
        self.n_extra = n_factors - n_base
        self.names = _factor_names(n_factors)[n_base:]
        self.kraws = [_krawtchouk(n_base + depth)[:, 3:] for depth in range(self.n_extra + 1)]
        self.best: tuple[int, ...] | None = None
        self.found: tuple[str, ...] = ()
        self.work = _SEARCH_WORK

    def run(self, candidates: list[str], classes: list[list[int]]) -> None:
        """Search the sets of ``p`` words of *candidates*; base factors in one of *classes* can be relabeled."""
        letters = _factor_names(self.n_base)
        masks = np.array([sum(1 << letters.index(c) for c in word) for word in candidates], dtype=np.int64)
        codewords = range(2**self.n_base)
        self.candidates = candidates
        self.odd = np.array([[(u & m).bit_count() & 1 for m in masks.tolist()] for u in codewords], dtype=np.intp)
        self.relabelings = _relabelings(masks, self.n_base, classes)
        self.cost = 300 + 2**self.n_base + len(self.relabelings)
        self._visit(0, np.array([u.bit_count() for u in codewords], dtype=np.intp), [])

    def generators(self) -> tuple[str, ...]:
        """Return the least aberrant set found, as generators such as ``("D=AB", "E=AC")``."""
        return tuple(f"{name}={word}" for name, word in zip(self.names, self.found, strict=True))

    def _first_of_its_kind(self, chosen: list[int]) -> bool:
        """Whether no relabeling maps the words *chosen* onto a set that comes earlier in order."""
        images = np.sort(self.relabelings[:, chosen], axis=1)
        differs = images != chosen
        first = differs.argmax(axis=1)  # where each image first differs, if it does
        return not np.any(differs.any(axis=1) & (images[np.arange(len(images)), first] < np.array(chosen)[first]))

    def _visit(self, start: int, weights: np.ndarray, chosen: list[int]) -> None:
        self.work -= self.cost
        if self.work < 0:
            raise SearchLimitError("The minimum-aberration search reached its work limit.")
        if chosen and not self._first_of_its_kind(chosen):
            return
        counts = (self.kraws[len(chosen)][weights].sum(axis=0) >> self.n_base).tolist()
        pattern = (*counts, *[0] * (self.n_extra - len(chosen)))
        if self.best is not None and pattern >= self.best:
            return
        if len(chosen) == self.n_extra:
            self.best, self.found = pattern, tuple(self.candidates[i] for i in chosen)
            return
        for i in range(start, len(self.candidates) - (self.n_extra - len(chosen)) + 1):
            self._visit(i + 1, weights + self.odd[:, i], [*chosen, i])


def _check_runs(n_runs: int) -> int:
    """Validate *n_runs* as a power of two and return ``log2(n_runs)``."""
    if int(n_runs) != n_runs:
        raise ValueError('The "n_runs" input must be an integer.')
    n_runs = int(n_runs)
    if n_runs < 2 or (n_runs & (n_runs - 1)) != 0:
        raise ValueError(f"The number of runs must be a power of 2 (4, 8, 16, ...); got {n_runs}.")
    return n_runs.bit_length() - 1


def _alias_chains(generators: list[str], factor_names: list[str]) -> list[str]:
    """Alias chains for the main effects and the two-factor interactions.

    The words are written without signs, so every generator must be positive.
    """
    words = _defining_relation_from_generators(generators, factor_names)
    if not words:
        return []

    k = len(factor_names)
    effects: list[frozenset[int]] = [frozenset([i]) for i in range(k)]
    effects += [frozenset(pair) for pair in itertools.combinations(range(k), 2)]

    chains = []
    for effect in effects:
        aliases = sorted(
            (_word_to_str(_multiply_words(effect, word), factor_names) for word in words),
            key=lambda s: (len(s), s),
        )
        chains.append(f"{_word_to_str(effect, factor_names)} = " + " + ".join(aliases))
    return chains


def get_trade_off_table_entry(n_runs: int = 8, n_factors: int = 7, display: bool = True) -> TradeOffTableEntry:
    """Report the resolution, generators and aliasing at a (runs, factors) pair.

    Answers the screening question "if I can afford *n_runs* experiments and I
    want to study *n_factors* factors, what do I lose?". The loss is aliasing:
    effects that the design cannot tell apart.

    Parameters
    ----------
    n_runs : int, default 8
        Number of experiments you can afford. Must be a power of two.
    n_factors : int, default 7
        Number of factors to study.
    display : bool, default True
        Print a human-readable report as well as returning it. Set to
        ``False`` to keep the function quiet.

    Returns
    -------
    TradeOffTableEntry
        Resolution, generators, defining relation and alias chains. See the
        class for the full field list.

    Raises
    ------
    ValueError
        If *n_runs* or *n_factors* is not an integer, if *n_runs* is not a power of
        two, if *n_factors* is below 2, or if the factors cannot fit into the
        run budget.

    Examples
    --------
    >>> result = get_trade_off_table_entry(n_runs=8, n_factors=5, display=False)
    >>> result.label
    '2^(5-2) III'
    >>> result.generators
    ['D=AB', 'E=AC']

    A run budget larger than the full factorial needs is reported as
    replication rather than as an error:

    >>> get_trade_off_table_entry(n_runs=16, n_factors=3, display=False).label
    '2^3 (twice)'

    Also see
    --------
    trade_off_table : the same information for a whole grid of designs.
    """
    if int(n_factors) != n_factors:
        raise ValueError('The "n_factors" input must be an integer.')
    n_factors = int(n_factors)
    n_base = _check_runs(n_runs)
    n_runs = int(n_runs)
    if n_factors < 2:
        raise ValueError(f"At least 2 factors are needed to design an experiment; got {n_factors}.")

    if n_factors > n_base:
        _refuse_too_many_factors(n_runs, n_factors)
    names = _factor_names(n_factors)

    if n_factors <= n_base:
        # The budget covers the full factorial, possibly several times over.
        n_replicates = 2 ** (n_base - n_factors)
        how_often = {1: "full", 2: "twice", 4: "4 times", 8: "8 times"}.get(n_replicates, f"{n_replicates} times")
        result = TradeOffTableEntry(
            n_runs=n_runs,
            n_factors=n_factors,
            n_generators=0,
            resolution=None,
            roman=None,
            n_replicates=n_replicates,
            label=f"2^{n_factors} ({how_often})",
        )
    else:
        # Every generator here is positive: the search writes `name=word`, and `_MIN_ABERRATION` holds no negated
        # one. So the unsigned `_word_to_str` below is exact; a signed generator would need `_signed_defining_relation`.
        # TestDefiningWordsArePositive fails if one ever arrives.
        generators = list(minimum_aberration_generators(n_runs, n_factors))
        listed = 2 ** len(generators) - 1 <= _MAX_LISTED_WORDS  # 2^20 words of 25 factors in 32 runs take hours
        words = _defining_relation_from_generators(generators, names) if listed else []
        resolution = next(j for j, count in enumerate(_word_counts(n_base, generators)) if j and count)
        roman = _ROMAN.get(resolution, str(resolution))
        result = TradeOffTableEntry(
            n_runs=n_runs,
            n_factors=n_factors,
            n_generators=n_factors - n_base,
            resolution=resolution,
            roman=roman,
            generators=generators,
            defining_relation=[f"I={_word_to_str(word, names)}" for word in words],
            aliases=_alias_chains(generators, names) if listed else [],
            label=f"2^({n_factors}-{n_factors - n_base}) {roman}",
        )

    if display:
        print(_format_entry(result))  # noqa: T201
    return result


def _format_entry(result: TradeOffTableEntry) -> str:
    """Render a :class:`TradeOffTableEntry` as the printed report."""
    lines = [f"With {result.n_runs} experiments, and {result.n_factors} factors:"]
    if not result.generators:
        lines.append(f"  A full 2^{result.n_factors} factorial fits, run {result.label.split('(')[1].rstrip(')')}.")
        lines.append("  No aliasing: every effect is estimated free of every other effect.")
        return "\n".join(lines) + "\n"

    lines.append(f"  Design: {result.label}")
    lines.append(f"  Resolution: {result.roman}")
    label = "Generator:" if len(result.generators) == 1 else "Generators:"
    lines.append(f"  {label}")
    lines.extend(f"      {generator}" for generator in result.generators)
    lines.append("      (each generator may be used with a + or a - sign)")
    lines.append("  Aliasing (main effects and 2-factor interactions only):")
    if result.resolution is not None and result.resolution > 3:
        lines.append("      Main effects are not aliased with 2-factor interactions.")
    lines.extend(f"      {chain}" for chain in result.aliases)
    if not result.aliases:
        lines.append(f"      Not listed: the defining relation has {2**result.n_generators - 1:,} words.")
    return "\n".join(lines) + "\n"


def _cell_label(n_runs: int, n_factors: int) -> str:
    """Label for one cell of the trade-off table; empty when no design exists, ``"?"`` when it is not worked out."""
    try:
        return get_trade_off_table_entry(n_runs=n_runs, n_factors=n_factors, display=False).label
    except TooManyFactorsError:
        return ""
    except ValueError:  # the runs and factors are checked: too long a search, or too many factors to name
        return "?"


def trade_off_table(
    runs: Sequence[int] = (4, 8, 16, 32, 64),
    factors: Sequence[int] = (3, 4, 5, 6, 7, 8, 9),
    display: bool = True,
) -> pd.DataFrame:
    """Return the runs-against-factors trade-off table.

    The Python counterpart of R's ``tradeOffTable()``, which displays the
    table as a static image. Here it is computed, so it can be widened past
    the printed edge and the cells can be read programmatically.

    Reading the table: going down a column costs more experiments but buys
    resolution; going across a row studies more factors for the same money,
    at the cost of heavier aliasing. Blank cells are designs that do not
    exist (too many factors for that many runs). A ``"?"`` marks a design that
    exists but whose minimum-aberration generators are too costly to search
    for and are not in the tabulated catalog, or that has more than the 50
    factors that single letters can name.

    Parameters
    ----------
    runs : Sequence[int], default (4, 8, 16, 32, 64)
        Run budgets, one per row. Each must be a power of two.
    factors : Sequence[int], default (3, 4, 5, 6, 7, 8, 9)
        Factor counts, one per column.
    display : bool, default True
        Print the table as well as returning it. Set to ``False`` to keep the
        function quiet.

    Returns
    -------
    pd.DataFrame
        Rows indexed by run count, columns by factor count. Each cell is a
        label such as ``"2^(5-2) III"``, ``"2^3 (full)"`` or ``"2^3 (twice)"``;
        impossible combinations are the empty string, and designs too costly to
        search for, or of more than 50 factors, are ``"?"``.

    Raises
    ------
    ValueError
        If a run count is not a power of two, or a factor count is below 2.

    Examples
    --------
    >>> table = trade_off_table(display=False)
    >>> table.loc[8, 5]
    '2^(5-2) III'
    >>> table.loc[16, 4]
    '2^4 (full)'

    Also see
    --------
    get_trade_off_table_entry : generators and alias chains for a single cell of this table.
    """
    for n_runs in runs:
        _check_runs(n_runs)
    for n_factors in factors:
        if int(n_factors) != n_factors or n_factors < 2:
            raise ValueError(f"Each factor count must be an integer of at least 2; got {n_factors}.")
    cells = {n_runs: {n_factors: _cell_label(n_runs, n_factors) for n_factors in factors} for n_runs in runs}

    table = pd.DataFrame(cells).T
    table.index.name = "runs"
    table.columns.name = "factors"
    if display:
        print(table.to_string())  # noqa: T201
    return table
