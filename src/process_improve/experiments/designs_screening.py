# (c) Kevin Dunn, 2010-2026. MIT License.

"""Screening designs: fractional factorial, Plackett-Burman, Taguchi.

All functions accept a list of ``Factor`` objects and return a raw coded
numpy array.  Post-processing (center points, replication, randomization,
Column/Expt conversion) is handled by ``designs_utils.build_design_result``.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import math
import operator
import re
import warnings
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from process_improve._warnings import user_stacklevel
from process_improve.experiments._blocking import block_tails
from process_improve.experiments._classical import fracfact, pbdesign
from process_improve.experiments._finite_fields import hadamard_matrix
from process_improve.experiments._orthogonal_arrays import ORTHOGONAL_ARRAY_NAMES
from process_improve.experiments._orthogonal_arrays import orthogonal_array as stored_array
from process_improve.experiments._words import MAX_RELATION_WORDS, codeword_weights, joined, words_of_length
from process_improve.experiments.designs_utils import categorical_codes

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    from process_improve.experiments.factor import DesignResult, Factor

# Minimum-aberration 2^(k-p) fractional factorials for 5 to 11 factors, and in 32 runs for 12 to 25
# factors, keyed by the number of factors and then by the run count 2^(k-p). Letters name factors
# by position, in the textbook convention A, B, ..., H, J, K, L, ... (I stands for the identity),
# and the derived factors are the last p. The half fraction, with the last factor equal to the
# product of all the others, is built for any k, so it is not listed. The designs for 5 to 11
# factors are the standard ones (Montgomery, "Design and Analysis of Experiments", Chapter 8); an
# exhaustive search over every generator set confirmed that each has minimum aberration, and the
# tests pin its word-length pattern. Those in 32 runs for 12 to 25 factors are what that search
# (trade_off._search_minimum_aberration) returns, over 0.66 to 10.4 million generator sets each;
# they are listed because the search takes seconds, and their word-length patterns are those of
# Chen, Sun and Wu (1993, International Statistical Review 61, 131-145). The fractions of 12 to 50
# factors in 64 and 128 runs are read from a data file (_read_minimum_aberration_file).
_MIN_ABERRATION: dict[int, dict[int, tuple[str, ...]]] = {
    5: {8: ("D=AB", "E=AC")},
    6: {16: ("E=ABC", "F=BCD"), 8: ("D=AB", "E=AC", "F=BC")},
    7: {
        32: ("F=ABCD", "G=ABDE"),
        16: ("E=ABC", "F=BCD", "G=ACD"),
        8: ("D=AB", "E=AC", "F=BC", "G=ABC"),
    },
    8: {
        64: ("G=ABCD", "H=ABEF"),
        32: ("F=ABC", "G=ABD", "H=BCDE"),
        16: ("E=BCD", "F=ACD", "G=ABC", "H=ABD"),
    },
    9: {
        128: ("H=ACDFG", "J=BCEFG"),
        64: ("G=ABCD", "H=ACEF", "J=CDEF"),
        32: ("F=BCDE", "G=ACDE", "H=ABDE", "J=ABCE"),
        16: ("E=ABC", "F=BCD", "G=ACD", "H=ABD", "J=ABCD"),
    },
    10: {
        256: ("J=ABCDEF", "K=ABCDGH"),
        128: ("H=ABCG", "J=BCDE", "K=ACDF"),
        64: ("G=BCDF", "H=ACDF", "J=ABDE", "K=ABCE"),
        32: ("F=ABCD", "G=ABCE", "H=ABDE", "J=ACDE", "K=BCDE"),
        16: ("E=ABC", "F=BCD", "G=ACD", "H=ABD", "J=ABCD", "K=AB"),
    },
    11: {
        512: ("K=ABCDEF", "L=ABCGHJ"),
        256: ("J=ABCDE", "K=ABCFG", "L=ABDFH"),
        128: ("H=ABCG", "J=BCDE", "K=ACDF", "L=ABCDEFG"),
        64: ("G=CDE", "H=ABCD", "J=ABF", "K=BDEF", "L=ADEF"),
        32: ("F=ABC", "G=BCD", "H=CDE", "J=ACD", "K=ADE", "L=BDE"),
        16: ("E=ABC", "F=BCD", "G=ACD", "H=ABD", "J=ABCD", "K=AB", "L=AC"),
    },
    12: {32: ("F=ABC", "G=ABD", "H=ABE", "J=ACD", "K=ACE", "L=ADE", "M=BCD")},
    13: {32: ("F=ABC", "G=ABD", "H=ABE", "J=ACD", "K=ACE", "L=ADE", "M=BCD", "N=BCE")},
    14: {32: ("F=ABC", "G=ABD", "H=ABE", "J=ACD", "K=ACE", "L=ADE", "M=BCD", "N=BCE", "O=BDE")},
    15: {32: ("F=ABC", "G=ABD", "H=ABE", "J=ACD", "K=ACE", "L=ADE", "M=BCD", "N=BCE", "O=BDE", "P=CDE")},
    16: {32: ("F=ABC", "G=ABD", "H=ABE", "J=ACD", "K=ACE", "L=ADE", "M=BCD", "N=BCE", "O=BDE", "P=CDE", "Q=ABCDE")},
    17: {
        32: ("F=AB", "G=AC", "H=AD", "J=AE", "K=BCD", "L=BCE", "M=BDE", "N=CDE", "O=ABCD", "P=ABCE", "Q=ABDE", "R=ACDE")
    },
    18: {
        32: (
            "F=AB",
            "G=AC",
            "H=AD",
            "J=AE",
            "K=BC",
            "L=BCD",
            "M=BCE",
            "N=BDE",
            "O=CDE",
            "P=ABCD",
            "Q=ABCE",
            "R=ABDE",
            "S=ACDE",
        )
    },
    19: {
        32: (
            "F=AB",
            "G=AC",
            "H=AD",
            "J=AE",
            "K=BC",
            "L=BD",
            "M=BCD",
            "N=BCE",
            "O=BDE",
            "P=CDE",
            "Q=ABCD",
            "R=ABCE",
            "S=ABDE",
            "T=ACDE",
        )
    },
    20: {
        32: (
            "F=AB",
            "G=AC",
            "H=AD",
            "J=AE",
            "K=BC",
            "L=BD",
            "M=BE",
            "N=ACD",
            "O=ACE",
            "P=ADE",
            "Q=BCD",
            "R=BCE",
            "S=BDE",
            "T=ACDE",
            "U=BCDE",
        )
    },
    21: {
        32: (
            "F=AB",
            "G=AC",
            "H=AD",
            "J=AE",
            "K=BC",
            "L=BD",
            "M=BE",
            "N=ACD",
            "O=ACE",
            "P=ADE",
            "Q=BCD",
            "R=BCE",
            "S=BDE",
            "T=ACDE",
            "U=BCDE",
            "V=ABCDE",
        )
    },
    22: {
        32: (
            "F=AB",
            "G=AC",
            "H=AD",
            "J=AE",
            "K=BC",
            "L=BD",
            "M=BE",
            "N=ACD",
            "O=ACE",
            "P=ADE",
            "Q=BCD",
            "R=BCE",
            "S=BDE",
            "T=CDE",
            "U=ABCD",
            "V=ACDE",
            "W=BCDE",
        )
    },
    23: {
        32: (
            "F=AB",
            "G=AC",
            "H=AD",
            "J=AE",
            "K=BC",
            "L=BD",
            "M=BE",
            "N=ACD",
            "O=ACE",
            "P=ADE",
            "Q=BCD",
            "R=BCE",
            "S=BDE",
            "T=CDE",
            "U=ABCD",
            "V=ABCE",
            "W=ABDE",
            "X=ACDE",
        )
    },
    24: {
        32: (
            "F=AB",
            "G=AC",
            "H=AD",
            "J=AE",
            "K=BC",
            "L=BD",
            "M=BE",
            "N=ACD",
            "O=ACE",
            "P=ADE",
            "Q=BCD",
            "R=BCE",
            "S=BDE",
            "T=CDE",
            "U=ABCD",
            "V=ABCE",
            "W=ABDE",
            "X=ACDE",
            "Y=BCDE",
        )
    },
    25: {
        32: (
            "F=AB",
            "G=AC",
            "H=AD",
            "J=AE",
            "K=BC",
            "L=BD",
            "M=BE",
            "N=CD",
            "O=CE",
            "P=ABC",
            "Q=ABD",
            "R=ABE",
            "S=ACD",
            "T=ACE",
            "U=BDE",
            "V=CDE",
            "W=ABDE",
            "X=ACDE",
            "Y=BCDE",
            "Z=ABCDE",
        )
    },
}
_TABLE_LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZabcdefghjklmnopqrstuvwxyz"  # without I and i, as trade_off._FACTOR_NAMES


def _read_minimum_aberration_file() -> None:
    """Add the fractions of 12 to 50 factors in 64 and 128 runs to the table.

    No exhaustive search reaches them. ``scripts/minimum_aberration_table.py`` found them, and the tests check
    that each has the word-length pattern of the published minimum-aberration design that the file's sources give.
    """
    path = Path(__file__).resolve().parents[1] / "datasets" / "experiments" / "minimum_aberration.json"
    for runs, by_factors in json.loads(path.read_text(encoding="utf-8"))["designs"].items():
        n_base = int(runs).bit_length() - 1
        for k, words in by_factors.items():
            named = zip(_TABLE_LETTERS[n_base : int(k)], words.split(), strict=True)
            _MIN_ABERRATION.setdefault(int(k), {})[int(runs)] = tuple(f"{name}={word}" for name, word in named)


_read_minimum_aberration_file()
_MAX_TABULATED_FACTORS = 11

# (derived factor index, base factor indices): one generator, e.g. D=ABC is (3, [0, 1, 2]).
_Generator = tuple[int, list[int]]


def dispatch_fractional_factorial(
    factors: list[Factor],
    resolution: int | None = None,
    generators: list[str] | None = None,
    n_runs: int | None = None,
    n_blocks: int | None = None,
) -> tuple[np.ndarray, dict]:
    """Generate a 2-level fractional factorial design.

    Parameters
    ----------
    factors : list[Factor]
        Continuous factors (all treated as 2-level).
    resolution : int or None
        Desired minimum resolution (3 or more). The design is the minimum-aberration
        fraction with the fewest runs that reaches it, so its resolution can be higher.
        When neither *resolution* nor *generators* is given, the design is the half
        fraction 2^(k-1), of resolution k. With *generators*, it is checked instead:
        generators that reach a lower resolution raise ``ValueError``.
    generators : list[str] or None
        Explicit generator strings, e.g. ``["D=ABC", "E=AC"]``.  When given,
        these are translated into ``fracfact`` generator notation. A right-hand side may
        name a factor that another generator derives: ``"F=CDE"`` with ``"E=ABCD"`` is
        ``F=AB``, as ``"generators_used"`` then writes it.
    n_runs : int or None
        Runs of the fraction, a power of two: the minimum-aberration fraction of that size
        (#956). With *resolution*, the fraction must reach it. Ignored with *generators*.
    n_blocks : int or None
        Blocks the design is to be split into, 2, 4, 8, ... (#1593). When the fraction chosen
        above cannot be split so without confounding a main effect with blocks, and another
        fraction of its size can, the design is the one of least aberration among those, and
        a ``UserWarning`` names both. Its resolution can be lower; with *resolution* it must
        still reach it. Ignored with *generators*.

    Returns
    -------
    tuple[np.ndarray, dict]
        Coded design matrix (-1 / +1) and metadata dict with keys
        ``"generators_used"``, ``"defining_relation"`` and ``"resolution"``, the
        resolution the design achieves, and ``"fraction_note"`` when the fraction was chosen
        for the blocks. A word of the defining relation that is -1 on
        every run (from a negated generator such as ``"D=-AB"``) is written ``"I=-ABD"``.
        A defining relation of more than 1023 words (more than ten generators) is not
        listed: ``"defining_relation_note"`` says so, and :func:`defining_relation` lists it up to 24
        generators.

    Raises
    ------
    ValueError
        If fewer than 3 factors are given without generators, if *resolution* is below 3
        or above the number of factors, if *generators*, the *n_runs* fraction or the fraction
        that splits into *n_blocks* blocks fall short of *resolution*, or if no minimum-aberration
        fraction of *n_runs* runs is tabulated or quick to search.
    """
    factor_names = [f.name for f in factors]
    k = len(factors)
    note = None

    if generators:
        derived_idx, rhs_indices = _parse_generators(factor_names, generators)
        coded_matrix = _fracfact_from_indices(k, derived_idx, rhs_indices)
        parsed = [(lhs, rhs) for lhs, (rhs, _negated) in zip(derived_idx, rhs_indices, strict=True)]
        signs = [-1 if negated else 1 for _rhs, negated in rhs_indices]
        generators_used = [
            _written_generator(lhs, rhs, negated, factor_names)
            for lhs, (rhs, negated) in zip(derived_idx, rhs_indices, strict=True)
        ]
    else:
        parsed = _fraction_without_generators(k, resolution, n_runs)
        if n_blocks is not None:
            parsed, note = _fraction_for_blocks(parsed, factor_names, n_blocks)
        signs = [1] * len(parsed)
        coded_matrix = _fracfact_from_indices(k, [lhs for lhs, _ in parsed], [(rhs, False) for _, rhs in parsed])
        generators_used = [_written_generator(lhs, rhs, False, factor_names) for lhs, rhs in parsed]

    achieved = _resolution(k, parsed)
    if resolution is not None and achieved < resolution:  # a fraction sized by its resolution alone reaches it
        blocks = None if note is None else n_blocks
        raise ValueError(_short_of_resolution(k, len(coded_matrix), (resolution, achieved), generators, blocks))
    meta: dict = {"generators_used": generators_used, "resolution": achieved}
    if note is not None:
        warnings.warn(note, UserWarning, stacklevel=user_stacklevel())
        meta["fraction_note"] = note
    n_words = 2 ** len(parsed) - 1
    if n_words <= _MAX_LISTED_WORDS:
        meta["defining_relation"] = _listed_words(_defining_word_masks(parsed, signs), factor_names)
    else:
        listed = "defining_relation(design) lists them all" if n_words <= MAX_RELATION_WORDS else "too many to list"
        meta["defining_relation_note"] = (
            f"The defining relation has {n_words} words, more than the {_MAX_LISTED_WORDS} a design lists; {listed}."
        )
    return coded_matrix, meta


def _fraction_without_generators(k: int, resolution: int | None, n_runs: int | None) -> list[_Generator]:
    """Return the fraction of *k* factors that *n_runs* or *resolution* sizes; the half fraction with neither."""
    if k < 3:
        raise ValueError(f"A fractional factorial needs at least 3 factors, got {k}; use a full factorial.")
    if resolution is not None and not 3 <= resolution <= k:
        raise ValueError(
            f"A fractional factorial in {k} factors has a resolution from 3 to {k} (the half fraction); "
            f"got resolution={resolution}. Use a full factorial for more."
        )
    if n_runs is not None:
        return _fraction_of_size(k, n_runs)
    if resolution is None:
        return [(k - 1, list(range(k - 1)))]
    return _minimum_aberration_generators(k, resolution)


def _short_of_resolution(
    k: int, n_runs: int, resolutions: tuple[int, int], generators: list[str] | None, n_blocks: int | None
) -> str:
    """Say why a design reaches less than the resolution asked for: *resolutions* holds both, asked then reached.

    The cause is the *generators* that were given, the *n_blocks* the fraction was chosen for, or the
    number of runs.
    """
    resolution, achieved = resolutions
    if generators:
        return (
            f"The generators {list(generators)} give a resolution-{achieved} design, below the resolution={resolution} "
            "asked for. Pass either generators or resolution, or generators that reach the resolution."
        )
    if n_blocks is not None:
        return (
            f"No {n_runs}-run fraction of {k} factors both reaches resolution={resolution} and splits "
            f"into {n_blocks} blocks without confounding a main effect with blocks: those that split reach "
            f"resolution {achieved}. Give fewer blocks, a larger budget or a lower resolution."
        )
    return (
        f"The {n_runs}-run fraction of {k} factors reaches resolution {achieved}, below the "
        f"resolution={resolution} asked for. Give a larger budget or a lower resolution."
    )


def _fraction_for_blocks(
    parsed: list[_Generator], factor_names: list[str], n_blocks: int
) -> tuple[list[_Generator], str | None]:
    """Return a fraction that splits into *n_blocks* blocks, and a note when it is not *parsed*.

    *parsed* is kept when it splits with every main effect clear of the blocks, when *n_blocks* is not
    2, 4, 8, ..., and when no fraction of its size splits so: the blocking then refuses the design in
    its own words. Otherwise the fraction is the one of least aberration among those that split
    (:func:`~process_improve.experiments.trade_off.blocked_minimum_aberration_generators`).
    """
    k = len(factor_names)
    n_base = k - len(parsed)
    n_runs = 2**n_base
    words = [sum(1 << i for i in (lhs, *rhs)) for lhs, rhs in parsed]  # tails add up, so the generators' words do
    if (
        n_blocks < 2
        or n_blocks & (n_blocks - 1)
        or k > n_runs - n_blocks
        or block_tails(k, n_base - n_blocks.bit_length() + 1, words) is not None
    ):
        return parsed, None
    chosen = _as_indices(_trade_off().blocked_minimum_aberration_generators(n_runs, k, n_blocks))
    was, now = (
        ", ".join(_written_generator(lhs, rhs, False, factor_names) for lhs, rhs in fraction)
        for fraction in (parsed, chosen)
    )
    resolutions = [_resolution(k, fraction) for fraction in (parsed, chosen)]
    return chosen, (
        f"The {n_runs}-run fraction of least aberration ({was}; resolution {resolutions[0]}) cannot be split into "
        f"{n_blocks} blocks without confounding a main effect with blocks. The design is the fraction of least "
        f"aberration among those that can: {now}; resolution {resolutions[1]}. Give fewer blocks or a larger "
        "budget to keep the first fraction."
    )


def defining_relation(design: DesignResult) -> list[str]:
    """Return every word of a two-level fraction's defining relation, up to 24 generators.

    A design lists its defining relation only up to ten generators (1023 words), because the
    relation doubles with each generator: a saturated 2^(15-11) design has 2047 words. This
    function works them out from the design's generators on request, in the design's own form:
    shortest first, each as ``"I=ABD"``, or ``"I=-ABD"`` where the word is -1 on every run.

    Parameters
    ----------
    design : DesignResult
        A two-level fraction, or a design built on one (such as a composite design on a
        fractional cube), from :func:`generate_design`.

    Returns
    -------
    list[str]
        The words of the defining relation; empty for a full factorial.

    Raises
    ------
    ValueError
        If the design has no generators and is not a full factorial, so it has no defining
        relation (a Plackett-Burman or optimal design, for example), or if it has more than
        24 generators: the list doubles with each generator, and 25 would take about 14 GB.

    Examples
    --------
    >>> from process_improve.experiments import Factor, generate_design
    >>> factors = [Factor(name=name, low=-1, high=1) for name in "ABCDEFGHJKLMNOP"]
    >>> design = generate_design(factors, design_type="fractional_factorial", resolution=3)
    >>> design.n_runs, design.defining_relation
    (19, None)
    >>> relation = defining_relation(design)
    >>> len(relation), relation[0]
    (2047, 'I=ABE')
    """
    if not design.generators:
        if design.design_type == "full_factorial":
            return []
        msg = f"design_type={design.design_type!r} has no generators, so it has no defining relation to list."
        raise ValueError(msg)
    names = list(design.factor_names)
    derived, terms = _parse_generators(names, design.generators)
    parsed = [(lhs, rhs) for lhs, (rhs, _negated) in zip(derived, terms, strict=True)]
    signs = [-1 if negated else 1 for _rhs, negated in terms]
    if (n_words := 2 ** len(parsed) - 1) > MAX_RELATION_WORDS:
        raise ValueError(
            f"The defining relation has {n_words:,} words, more than the {MAX_RELATION_WORDS:,} it can list. Its "
            f"shortest word has {_resolution(len(names), parsed)} letters: that is the design's resolution."
        )
    return _listed_words(_defining_word_masks(parsed, signs), names)


def _listed_words(words: list[tuple[int, int]], factor_names: list[str]) -> list[str]:
    """Return the words of a defining relation as strings, shortest first and then in factor order."""
    k = len(factor_names)
    ordered = sorted(words, key=lambda item: (item[0].bit_count(), [i for i in range(k) if item[0] >> i & 1]))
    return [_format_word(mask, sign, factor_names) for mask, sign in ordered]


#: Longest defining relation listed in the metadata (ten generators); a longer one is left out, since the
#: generators define it, and :func:`defining_relation` lists it on request up to 24 generators.
_MAX_LISTED_WORDS = 1023


def _format_word(mask: int, sign: int, factor_names: list[str]) -> str:
    """Format a defining word as ``"I=ABD"``, or ``"I=-ABD"`` in a fraction where the word is -1."""
    return ("I=-" if sign < 0 else "I=") + joined(
        (name for i, name in enumerate(factor_names) if mask >> i & 1), factor_names
    )


def _minimum_aberration_generators(k: int, resolution: int) -> list[_Generator]:
    """Choose the fewest-run fraction of resolution at least *resolution*.

    Up to 11 factors the fraction comes from the minimum-aberration table, and the half
    fraction is the answer whenever no smaller tabulated fraction reaches *resolution*.
    Beyond 11 factors :func:`_search_fraction` finds the fewest runs that reach it, and
    :func:`_strongest_at_size` then takes the best fraction of that size.
    """
    half_fraction = [(k - 1, list(range(k - 1)))]
    if k > _MAX_TABULATED_FACTORS:
        return _strongest_at_size(k, _search_fraction(k, resolution))
    for _n_runs, entry in sorted(_MIN_ABERRATION.get(k, {}).items()):
        candidate = [(_TABLE_LETTERS.index(g[0]), [_TABLE_LETTERS.index(c) for c in g[2:]]) for g in entry]
        if _resolution(k, candidate) >= resolution:
            return candidate
    return half_fraction


def _fraction_of_size(k: int, n_runs: int) -> list[_Generator]:
    """Return the minimum-aberration fraction of *k* factors in *n_runs* runs (a power of two).

    The half fraction is the one with a single generator; other sizes come from the
    minimum-aberration table up to 11 factors, else from the generator search of
    :func:`~process_improve.experiments.trade_off.minimum_aberration_generators`, which raises
    a ``ValueError`` naming the size of the search when it is too large.
    """
    trade_off = _trade_off()
    if n_runs == 2 ** (k - 1):
        return [(k - 1, list(range(k - 1)))]
    entry = _MIN_ABERRATION.get(k, {}).get(n_runs)
    if entry is not None:
        return [(_TABLE_LETTERS.index(g[0]), [_TABLE_LETTERS.index(c) for c in g[2:]]) for g in entry]
    if k > len(trade_off._FACTOR_NAMES):
        raise ValueError(f"No minimum-aberration fraction of {k} factors is searched; supply the generators.")
    return _as_indices(trade_off.minimum_aberration_generators(n_runs, k))


def _trade_off() -> ModuleType:
    """Return :mod:`~process_improve.experiments.trade_off`, imported here because it imports this module."""
    from process_improve.experiments import trade_off  # noqa: PLC0415

    return trade_off


def _as_indices(generators: tuple[str, ...]) -> list[_Generator]:
    """Turn generators such as ``("D=AB",)`` from the minimum-aberration search into column indices."""
    names = _trade_off()._FACTOR_NAMES
    return [(names.index(g[0]), [names.index(c) for c in g[2:]]) for g in generators]


def _strongest_at_size(k: int, found: list[_Generator]) -> list[_Generator]:
    """Return the best fraction with as many runs as *found*.

    It is the minimum-aberration fraction where scoring every generator set is quick
    (:func:`~process_improve.experiments.trade_off.minimum_aberration_generators`), as it is
    for 12 to 15 factors in 16 runs. Otherwise it is the fraction of the highest resolution
    the generator search reaches at that size: 16 factors in 32 runs are resolution IV,
    though resolution III was asked for.
    """
    trade_off = _trade_off()
    n_base = k - len(found)
    if k <= len(trade_off._FACTOR_NAMES):
        with contextlib.suppress(trade_off.SearchLimitError):
            return _as_indices(trade_off.minimum_aberration_generators(2**n_base, k))
    reached = _resolution(k, found)
    for stronger in range(n_base + 1, reached, -1):  # a generator's word has at most n_base + 1 letters
        better = _search_at_size(k, n_base, stronger)
        if better is not None:
            return better
    return found


#: Branches the generator search for more than 11 factors may try at one run size
#: before it moves to the next larger size; it keeps the search to about a second.
_SEARCH_NODE_LIMIT = 200_000


def _search_fraction(k: int, resolution: int) -> list[_Generator]:
    """Find a 2^(k-p) fraction of resolution at least *resolution*, trying the fewest runs first.

    At each run size ``2^(k-p)`` :func:`_search_at_size` looks for one; the half fraction,
    of resolution ``k``, always qualifies.
    """
    for n_base in range(max(2, k.bit_length()), k - 1):
        found = _search_at_size(k, n_base, resolution)
        if found is not None:
            return found
    return [(k - 1, list(range(k - 1)))]  # the half fraction, of resolution k


def _search_at_size(k: int, n_base: int, resolution: int) -> list[_Generator] | None:
    """Find generators for k factors on *n_base* base factors that reach *resolution*, or None.

    A depth-first search picks the ``k - n_base`` generator words one at a time, keeping
    only choices that leave every word of the defining relation at least *resolution*
    letters long. It gives up after :data:`_SEARCH_NODE_LIMIT` branches (or when there are
    too many candidate words to start), so None does not prove that no such fraction exists.
    """
    # A generator word is the derived factor times at least resolution - 1 base factors.
    sizes = range(max(2, resolution - 1), n_base + 1)
    if sum(math.comb(n_base, size) for size in sizes) > _SEARCH_NODE_LIMIT:
        return None  # too many candidate words to search at this size
    candidates = [sum(1 << i for i in combo) for size in sizes for combo in itertools.combinations(range(n_base), size)]
    found = _search_generator_words(candidates, n_base, k - n_base, resolution)
    if found is None:
        return None
    return [(n_base + j, [i for i in range(n_base) if mask >> i & 1]) for j, mask in enumerate(found)]


def _search_generator_words(candidates: list[int], n_base: int, n_extra: int, resolution: int) -> list[int] | None:
    """Depth-first search for *n_extra* generator words (bit masks of base factors), or None."""
    nodes = 0

    def extend(start: int, words: list[int], chosen: list[int]) -> list[int] | None:
        nonlocal nodes
        if len(chosen) == n_extra:
            return chosen
        for index in range(start, len(candidates)):
            nodes += 1
            if nodes > _SEARCH_NODE_LIMIT:
                return None
            generator = candidates[index] | (1 << (n_base + len(chosen)))
            new_words = [generator] + [word ^ generator for word in words]
            if all(word.bit_count() >= resolution for word in new_words):
                found = extend(index + 1, words + new_words, [*chosen, candidates[index]])
                if found is not None or nodes > _SEARCH_NODE_LIMIT:
                    return found
        return None

    return extend(0, [], [])


def _defining_word_masks(generators: list[_Generator], signs: list[int] | None = None) -> list[tuple[int, int]]:
    """Return every word of the defining relation as ``(bit mask of factors, sign)``.

    A generator's word is its derived factor times its base factors; the defining
    relation holds every product of those words (symmetric differences, since each
    factor squares to the identity), and a product's sign is the product of the signs
    of the generators in it. No product is the identity: each generator word holds its
    own derived factor.
    """
    words: list[tuple[int, int]] = []
    for (lhs, rhs), sign in zip(generators, signs or [1] * len(generators), strict=True):
        mask = 1 << lhs
        for index in rhs:
            mask ^= 1 << index  # a repeated base factor cancels
        words += [(mask, sign)] + [(word ^ mask, word_sign * sign) for word, word_sign in words]
    return words


def _resolution(k: int, generators: list[_Generator]) -> int:
    """Return the length of the shortest word of the defining relation, without listing its ``2**p`` words.

    The design's columns span a code over its base factors, and the defining words are the words of its dual, counted
    by the MacWilliams identities (:func:`~process_improve.experiments._words.words_of_length`). That work grows with
    the runs, not the words: 45 factors in 64 runs have 2**39 words. A fraction of no more words than runs lists
    them, which is cheaper.
    """
    if 2 * len(generators) <= k:  # no more words than runs: listing them is the cheaper count
        return min(mask.bit_count() for mask, _ in _defining_word_masks(generators))
    derived = {lhs for lhs, _ in generators}
    position = {factor: j for j, factor in enumerate(i for i in range(k) if i not in derived)}
    columns = [sum(1 << position[i] for i, n in Counter(rhs).items() if n % 2) for _, rhs in generators]  # AAB is B
    weights = codeword_weights([1 << j for j in range(len(position))] + columns, len(position))
    return next(length for length in range(1, k + 1) if words_of_length(weights, k, length))


def _parse_generator_word(word: str, factor_names: list[str]) -> list[int]:
    """Parse a generator word (e.g. ``"ABC"``) into factor indices by NAME.

    Uses the same convention as ``evaluate._parse_word``: character-by-character
    when every factor name is a single character, greedy longest-name-first
    matching otherwise. Unlike that helper, unparseable content raises instead
    of being silently skipped: a generator that does not resolve to real
    factors would otherwise produce a design for the wrong fraction.

    The names may also be joined with ``*`` or ``:`` (``"A*B*C"``, ``"Temp*Feed"``), as a
    block generator is written; each part is then one factor's whole name.
    """
    name_to_idx = {name: i for i, name in enumerate(factor_names)}
    if "*" in word or ":" in word:
        parts = [part.strip() for part in word.replace(":", "*").split("*")]
        unknown = [part for part in parts if part not in name_to_idx]
        if unknown:
            raise ValueError(f"Generator word {word!r} refers to {unknown[0]!r}, which is not a factor name.")
        return [name_to_idx[part] for part in parts]
    indices: list[int] = []
    if all(len(n) == 1 for n in factor_names):
        for ch in word:
            if ch not in name_to_idx:
                raise ValueError(f"Generator word {word!r} refers to {ch!r}, which is not a factor name.")
            indices.append(name_to_idx[ch])
        return indices
    remaining = word
    sorted_names = sorted(name_to_idx, key=len, reverse=True)
    while remaining:
        for name in sorted_names:
            if remaining.startswith(name):
                indices.append(name_to_idx[name])
                remaining = remaining[len(name) :]
                break
        else:
            raise ValueError(f"Generator word {word!r} does not resolve to factor names {factor_names}.")
    return indices


def _written_generator(lhs: int, rhs: list[int], negated: bool, factor_names: list[str]) -> str:
    """Write a generator as ``D=AB`` (``D=-AB`` when negated), and as ``Time=Temperature:Speed`` for longer names."""
    return f"{factor_names[lhs]}={'-' if negated else ''}{joined((factor_names[i] for i in rhs), factor_names)}"


def _parse_generators(factor_names: list[str], generators: list[str]) -> tuple[list[int], list[tuple[list[int], bool]]]:
    """Parse and validate generator strings into (derived indices, rhs terms), each term in the base factors.

    A right-hand side may name a factor that another generator derives: see :func:`_in_base_factors`.
    """
    derived_idx: list[int] = []
    rhs_indices: list[tuple[list[int], bool]] = []
    for g in generators:
        if "=" not in g:
            raise ValueError(f"Generator {g!r} must have the form 'D=ABC' (or 'D=-ABC').")
        lhs_word, rhs_word = (part.strip() for part in g.split("=", 1))
        negated = rhs_word.startswith("-")
        rhs_word = rhs_word.lstrip("+-").strip()
        lhs = _parse_generator_word(lhs_word, factor_names)
        if len(lhs) != 1:
            raise ValueError(f"Generator {g!r}: the left-hand side must be exactly one factor.")
        rhs = _parse_generator_word(rhs_word, factor_names)
        if not rhs:
            raise ValueError(f"Generator {g!r}: the right-hand side names no factors.")
        if lhs[0] in rhs:
            raise ValueError(f"Generator {g!r}: the left-hand factor may not appear on the right-hand side.")
        if lhs[0] in derived_idx:
            raise ValueError(f"Generator {g!r}: factor {factor_names[lhs[0]]!r} is derived more than once.")
        derived_idx.append(lhs[0])
        rhs_indices.append((rhs, negated))
    return derived_idx, _in_base_factors(derived_idx, rhs_indices, generators, factor_names)


def _in_base_factors(
    derived: list[int], terms: list[tuple[list[int], bool]], generators: list[str], factor_names: list[str]
) -> list[tuple[list[int], bool]]:
    """Write in the base factors each right-hand side that names a factor another generator derives.

    ``"F=CDE"`` with ``"E=ABCD"`` is F = CD x ABCD = AB: a factor named twice cancels, since each column squared
    is a column of ones, and the signs multiply. The factors left keep the order they are first named in, and a
    right-hand side of base factors alone is left as written. Each pass replaces the derived factors once, so a
    factor still named after as many passes as there are generators is derived, through the others, from itself.
    Such a set is refused even where it has one solution, as ``"D=CEF"``, ``"C=-AD"`` and ``"F=BC"`` do: write
    it in the base factors.

    Raises
    ------
    ValueError
        If the generators derive factors from one another in a cycle, or if a right-hand side, written in the base
        factors, cancels out, is one factor, or is another generator's: its factor would then stay at one level, or
        be aliased with another factor.
    """
    rewritten = [j for j, (rhs, _negated) in enumerate(terms) if set(rhs) & set(derived)]
    for _ in derived:
        rules = dict(zip(derived, terms, strict=True))
        terms = [_substituted(term, rules) if j in rewritten else term for j, term in enumerate(terms)]
    if cycle := [generators[j] for j in rewritten if set(terms[j][0]) & set(derived)]:
        msg = f"Generators {cycle} cannot be written in the base factors: they derive factors from one another "
        raise ValueError(msg + "in a cycle, or from a factor derived in one.")
    columns = [{i for i, n in Counter(rhs).items() if n % 2} for rhs, _negated in terms]
    for j in rewritten:
        lhs, (rhs, negated), name = derived[j], terms[j], generators[j]
        written = f"Generator {name!r} is {_written_generator(lhs, rhs, negated, factor_names)!r} in the base factors"
        same = [i for i, column in enumerate(columns) if i != j and column == columns[j]]
        if not rhs:
            msg = f"Generator {name!r}: in the base factors its right-hand side cancels out, so "
            raise ValueError(msg + f"{factor_names[lhs]!r} would stay at one level.")
        if len(rhs) == 1:
            raise ValueError(f"{written}, so {factor_names[lhs]!r} would be aliased with {factor_names[rhs[0]]!r}.")
        if same:
            msg = f"{written}, the right-hand side of {generators[same[0]]!r}, so {factor_names[lhs]!r} would be "
            raise ValueError(msg + f"aliased with {factor_names[derived[same[0]]]!r}.")
    return terms


def _substituted(term: tuple[list[int], bool], rules: dict[int, tuple[list[int], bool]]) -> tuple[list[int], bool]:
    """Put each derived factor's own term in its place in ``term``; a factor named twice cancels."""
    rhs, negated = term
    word: dict[int, None] = {}  # a dict, for the order the factors are first named in
    for i in rhs:
        part, part_negated = rules.get(i, ([i], False))
        negated ^= part_negated
        for factor in part:
            if factor in word:
                del word[factor]
            else:
                word[factor] = None
    return list(word), negated


def _fracfact_from_indices(k: int, derived_idx: list[int], rhs_indices: list[tuple[list[int], bool]]) -> np.ndarray:
    """Build the coded matrix for parsed generators, with column ``i`` belonging to factor ``i``.

    ``fracfact`` is handed canonical single letters (so multi-character factor names are
    never misread as products) and returns the base factors followed by the derived
    ones. The columns are then put back in factor order: returning that order
    once swapped columns silently whenever a derived factor was not the last one
    (e.g. ``"B=AC"`` with factors A, B, C).
    """
    base_idx = [i for i in range(k) if i not in derived_idx]

    letters = "abcdefghijklmnopqrstuvwxyz"
    if len(base_idx) > len(letters):
        raise ValueError(f"At most {len(letters)} base factors are supported; got {len(base_idx)}.")
    base_letter = {factor_index: letters[pos] for pos, factor_index in enumerate(base_idx)}
    tokens = [base_letter[i] for i in base_idx]
    for rhs, negated in rhs_indices:
        word = "".join(base_letter[i] for i in rhs)
        tokens.append(f"-{word}" if negated else word)

    # One non-empty token per factor, so fracfact returns exactly k columns, in the order
    # (bases..., derived...); map them back to factor order.
    coded = fracfact(" ".join(tokens))
    reordered = np.empty_like(coded)
    for position, factor_index in enumerate(base_idx + derived_idx):
        reordered[:, factor_index] = coded[:, position]
    return reordered


#: Plackett and Burman's (1946) generating row for 36 runs, as Montgomery's Table 8.23 prints it: the first
#: column of the design, each next column the one before moved down one run, then a run of minus signs.
#: Orders whose run count less one is a prime 3 mod 4 (12, 20, 24, 44, ...) are Paley's cyclic designs,
#: which the finite-field module builds; 36 is not one, so its row is kept here.
_PB_CYCLIC_ROWS = {36: "-+-+++---+++++-+++--+----+-+-++--+-"}


def _cyclic_design(row: str) -> np.ndarray:
    """Return the design a generating row of signs gives: its cyclic shifts as columns, then a run of minus signs."""
    first = np.array([1.0 if sign == "+" else -1.0 for sign in row])
    columns = np.column_stack([np.roll(first, shift) for shift in range(len(first))])
    return np.vstack([columns, -np.ones((1, len(first)))])


def plackett_burman_runs(n_factors: int, most: int | None = None) -> int:
    """Return the number of runs in the Plackett-Burman design for ``n_factors`` factors.

    The smallest multiple of 4 above ``n_factors`` for which a Hadamard matrix is
    built here: every order up to 232. The first gaps are 236, 260 and 268, which
    step up to the next multiple of 4. With ``most``, the largest such order up to
    ``most`` and up to 256, the most runs whose columns are searched (:func:`projection_columns`),
    and at least the smallest.
    """
    n = 4 * (n_factors // 4 + 1)
    while hadamard_matrix(n) is None:
        n += 4
    top = min(most or 0, _MOST_RUNS_SEARCHED)
    top = max(n, top - top % 4)
    while hadamard_matrix(top) is None:
        top -= 4
    return top


def dispatch_plackett_burman(factors: list[Factor], n_runs: int | None = None) -> tuple[np.ndarray, dict]:
    """Generate a Plackett-Burman screening design.

    The ``N``-run design is ``k`` columns of a normalized Hadamard matrix of order
    ``N``: ``n_runs``, or the smallest multiple of 4 above ``k`` that can be built (see
    :func:`plackett_burman_runs`). Where ``N - 1`` is a prime 3 mod 4 (12, 20, 24, 44,
    48, ... runs) the design is Paley's cyclic one, which is what Plackett and Burman
    (1946) printed for 12, 20, 24 and 44 runs; for 36 runs it is their own generating
    row. Powers of 2 are the classical construction (Sylvester's doubling), and the other
    orders (28, 40, 52, ..., and the Goethals-Seidel arrays at 92, 116, 156, 172 and 188)
    come from the constructions in :mod:`process_improve.experiments._finite_fields`,
    checked against ``H'H = N I``. A doubled design is used only where no cyclic one is
    built: it aliases some products of three columns completely with the intercept. A
    ``UserWarning`` names both run counts when ``N`` is above the smallest multiple of 4
    above ``k`` because that order is not built here.

    The ``k`` columns are those of the ``N - 1`` that alias the main effects least with
    two-factor interactions, and then the two-factor interactions least with each other
    (:func:`projection_columns`): with four factors in 8 runs, a resolution IV design
    rather than one that aliases a main effect completely with an interaction (#1586).

    Parameters
    ----------
    factors : list[Factor]
        Continuous factors.
    n_runs : int or None
        The run count ``N``, an order :func:`plackett_burman_runs` gives; ``None`` for the smallest.

    Returns
    -------
    tuple[np.ndarray, dict]
        Coded design matrix (-1 / +1) and metadata, including the ``construction``,
        the ``columns`` taken (counted from 1) and how they were found (``column_search``).
    """
    k = len(factors)
    n = n_runs or plackett_burman_runs(k)
    if n_runs is None and n > (smallest := 4 * (k // 4 + 1)):
        warnings.warn(
            f"No {smallest}-run Plackett-Burman design is built here, so the design for {k} factors has {n} runs.",
            UserWarning,
            stacklevel=user_stacklevel(),
        )
    design, construction = _plackett_burman_matrix(n)
    columns, search = projection_columns(design, k)
    return design[:, columns], {
        "construction": construction,
        "columns": [c + 1 for c in columns],
        "column_search": search,
        "note": f"Plackett-Burman design for {k} factors in {n} runs",
    }


def _plackett_burman_matrix(n: int) -> tuple[np.ndarray, str]:
    """Return all ``n - 1`` columns of the ``n``-run Plackett-Burman design, and its construction."""
    if n in _PB_CYCLIC_ROWS:
        return _cyclic_design(_PB_CYCLIC_ROWS[n]), f"cyclic_row_{n}"
    hadamard, construction = hadamard_matrix(n)  # type: ignore[misc]  # not None: n was chosen so
    # Paley's cyclic design (I+C(paley_q=n-1)) is Plackett and Burman's own; a doubled 12- or 20-run core
    # is not, and aliases some products of three columns completely with the intercept.
    doubled = n & (n - 1) != 0 and n not in (12, 20)
    if not (doubled and construction.startswith("I+C(paley_q=")):
        with contextlib.suppress(ValueError):  # no 1-, 12- or 20-run core for this order
            classical = pbdesign(n - 1)
            if classical.shape[0] == n:
                return classical, "classical"  # the 1-, 12- or 20-run core, doubled (Plackett and Burman, 1946)
    return hadamard[:, 1:].astype(float), construction


#: The most run-pair entries, summed over every set of columns, that the exhaustive column search adds up
#: (about a second for columns of one level count, a few for several); beyond it the columns are improved
#: one exchange at a time.
_EXHAUSTIVE_COLUMN_SEARCH = 3 * 10**7

#: The most runs whose agreement moments, up to the sixth power, are exact in int64.
_MOST_RUNS_SEARCHED = 256


def projection_columns(design: np.ndarray, k: int) -> tuple[list[int], str]:
    """Return the ``k`` columns of a strength-2 orthogonal array of least ``A3``, then ``A4``, and how they were found.

    Every column has the same number of levels: two, or more. ``A3`` and ``A4`` of the generalized word-length
    pattern (Tang and Deng 1999 for two levels, Xu and Wu 2001 for more) measure how much the main effects are
    aliased with two-factor interactions, and the two-factor interactions with each other; ties go to the least
    ``A5``, then ``A6``. With every column balanced and every pair orthogonal, minimizing them in turn is
    minimizing in turn the third to sixth power moments of the number of columns in which two runs agree
    (Xu 2003), which one matrix product gives for many sets of columns at once. Ties beyond keep the
    earliest columns, so a design whose first ``k`` columns are the best is unchanged. Every set is tried
    (``"exhaustive"``) when there are few enough. Otherwise (``"exchange"``) each start is improved by the
    best one-column exchange while that lowers the pattern, and the best result is kept. The starts are the
    first ``k`` columns, the last ``k`` (in a design doubled as ``[[H, H], [H, -H]]``, its fold-over half, of
    resolution IV), and columns chosen one at a time, each the best so far, from each of as many first
    columns as the same work as the exhaustive search allows. It can stop short of the best set.
    """
    n_columns = design.shape[1]
    if k >= n_columns:
        return list(range(n_columns)), "all"
    if len(design) > _MOST_RUNS_SEARCHED:
        # shortcut: the moments of a larger design can overflow int64, so it keeps its first k columns;
        # sum them in Python integers if a design for more than 254 factors is ever screened this way.
        return list(range(k)), "first"
    first, second = np.triu_indices(len(design), 1)
    agree = (design[first] == design[second]).T.astype(float)  # a column's agreements, one per pair of runs
    if math.comb(n_columns, k) * agree.shape[1] <= _EXHAUSTIVE_COLUMN_SEARCH:
        return _best_columns(agree, k), "exhaustive"
    one_greedy = agree.shape[1] * n_columns * min(k, n_columns - k)  # a move for each column it adds or takes
    seeds = range(min(n_columns, max(1, _EXHAUSTIVE_COLUMN_SEARCH // one_greedy)))
    starts = (list(range(k)), list(range(n_columns - k, n_columns)), *(_greedy_columns(agree, k, s) for s in seeds))
    return min((_exchanged_columns(agree, start) for start in starts), key=lambda found: found[1])[0], "exchange"


def _moments(agreements: np.ndarray) -> np.ndarray:
    """Return the third to sixth power moments of each row's agreement counts, which order (A3, ..., A6)."""
    counts = np.rint(agreements).astype(np.int64)
    return np.column_stack([(counts**power).sum(axis=1) for power in range(3, 7)])


def _least(keys: np.ndarray) -> int:
    """Return the row of least first key, then the next, the earliest of any ties (``np.lexsort`` is stable)."""
    return int(np.lexsort(keys.T[::-1])[0])


def _best_columns(agree: np.ndarray, k: int) -> list[int]:
    """Return the ``k`` rows of ``agree`` of least (A3, ..., A6), trying every set in lexicographic order."""
    sets = itertools.combinations(range(len(agree)), k)
    best: tuple[tuple[int, ...], tuple[int, ...]] | None = None
    while chunk := list(itertools.islice(sets, 20_000)):
        chosen = np.zeros((len(chunk), len(agree)))
        np.put_along_axis(chosen, np.array(chunk), 1.0, axis=1)
        keys = _moments(chosen @ agree)  # counts of at most k, exact in floating point
        i = _least(keys)
        if best is None or tuple(keys[i]) < best[0]:
            best = (tuple(keys[i]), chunk[i])
    return list(best[1])  # type: ignore[index]  # there is at least one set


def _key(agreements: np.ndarray) -> tuple[int, ...]:
    """Return the moments that order (A3, ..., A6), exactly, of one set of columns from its agreement counts."""
    return tuple(int(moment) for moment in _moments(agreements[None])[0])


def _best_move(
    rest: np.ndarray, agree: np.ndarray, candidates: np.ndarray, step: int = 1
) -> tuple[tuple[int, ...], int, int]:
    """Return the key, the row of ``rest`` and the candidate of the best set that adds a candidate column to a row.

    Each row of ``rest`` is the agreement counts of a set of columns; ``step=-1`` takes the candidate from it
    instead. One matrix product scores the third and fourth power moments of every move, as a column changes
    each run pair's ``r**p`` by ``(r + step)**p - r**p`` (whole numbers below 2**53, so exact); the moves tied
    there are ordered by their exact moments up to the sixth power. Ties beyond go to the earliest row, then
    the earliest candidate.
    """
    n_rows = len(rest)
    rise = np.vstack([(rest + step) ** power - rest**power for power in (3, 4)])
    gain = (agree[candidates] @ rise.T).T  # third powers for each row, then fourth: (2 * n_rows, n_candidates)
    base = np.vstack([(rest**power).sum(axis=1) for power in (3, 4)])
    keys = np.column_stack([(base[i][:, None] + gain[i * n_rows : (i + 1) * n_rows]).ravel() for i in (0, 1)])
    tied = np.flatnonzero((keys == keys[_least(keys)]).all(axis=1))
    rows, columns = np.divmod(tied, len(candidates))
    exact = [_key(rest[row] + step * agree[candidates[c]]) for row, c in zip(rows, columns, strict=True)]
    best = min(range(len(tied)), key=exact.__getitem__)
    return exact[best], int(rows[best]), int(candidates[columns[best]])


def _exchanged_columns(agree: np.ndarray, start: list[int]) -> tuple[list[int], tuple[int, ...]]:
    """Return ``start`` improved by the best one-column exchange while that lowers (A3, ..., A6), and its key."""
    chosen = list(start)
    key = _key(agree[chosen].sum(axis=0))
    while True:
        outside = np.array([c for c in range(len(agree)) if c not in chosen])
        rest = agree[chosen].sum(axis=0) - agree[chosen]  # the set left as each chosen column leaves it
        new_key, position, entering = _best_move(rest, agree, outside)
        if new_key >= key:
            return sorted(chosen), key
        key, chosen[position] = new_key, entering


def _greedy_columns(agree: np.ndarray, k: int, seed: int) -> list[int]:
    """Return ``k`` columns chosen one at a time, each move the one that gives the least (A3, ..., A6) so far.

    Columns are added to column ``seed`` when ``k`` is at most half of them, and otherwise taken from all but
    column ``seed``, the fewer moves.
    """
    adding = 2 * k <= len(agree)
    chosen = [seed] if adding else [c for c in range(len(agree)) if c != seed]
    while len(chosen) != k:
        candidates = np.array([c for c in range(len(agree)) if (c not in chosen) == adding])
        moved = _best_move(agree[chosen].sum(axis=0)[None], agree, candidates, 1 if adding else -1)[2]
        if adding:
            chosen.append(moved)
        else:
            chosen.remove(moved)
    return chosen


def _is_strength_two(array: np.ndarray) -> bool:
    """Whether every pair of columns shows every level combination equally often."""
    for i, j in itertools.combinations(range(array.shape[1]), 2):
        _, counts = np.unique(array[:, [i, j]], axis=0, return_counts=True)
        if len(counts) != (array[:, i].max() + 1) * (array[:, j].max() + 1) or counts.min() != counts.max():
            return False
    return True


def _taguchi_codes(factor: Factor, n_levels: int) -> np.ndarray:
    """Coded settings for a factor's ``n_levels`` levels: equally spaced, or its own ``levels`` coded to [-1, 1]."""
    if factor.type.value != "categorical" and factor.levels:
        low, high = float(factor.low), float(factor.high)  # type: ignore[arg-type]
        values = np.unique(np.asarray(factor.levels, dtype=float))
        return (values - (low + high) / 2.0) / ((high - low) / 2.0)
    return categorical_codes(n_levels)


def _assign_columns(
    free: list[int], needed: list[int], order: list[int], *, share: bool
) -> list[tuple[int, int]] | None:
    """Place each factor in a column of an array with ``free`` levels per column, or return ``None``.

    A factor takes a column of exactly its level count, or else one whose level count it
    divides (a 6-level column carries a 3-level factor). Factors are placed in ``order``.
    With ``share``, a column keeps what its first factor leaves: a 6-level column that
    carries a 3-level factor still offers 2 levels, so it carries a 2-level factor too,
    as Taguchi writes the L18 as one 2-level and seven 3-level columns. Each factor gets
    ``(column, place)``: its level is ``(level // place) % n`` for an ``n``-level factor,
    a digit of the column's level in mixed radix, so the factors sharing a column take
    every combination of their levels equally often.
    """
    capacity, place, used = list(free), [1] * len(free), [False] * len(free)
    placed: dict[int, tuple[int, int]] = {}
    for i in order:
        open_columns = [c for c in range(len(free)) if capacity[c] > 1 and (share or not used[c])]
        column = next((c for c in open_columns if capacity[c] == needed[i]), None)
        if column is None:
            column = next((c for c in open_columns if capacity[c] % needed[i] == 0), None)
        if column is None:
            return None
        placed[i] = (column, place[column])
        used[column] = True
        place[column] *= needed[i]
        capacity[column] //= needed[i]
    return [placed[i] for i in range(len(needed))]


def _least_aliased_columns(array: np.ndarray, free: list[int], needed: list[int]) -> list[tuple[int, int]] | None:
    """Place each factor in a column of its own level count, the columns that alias least, or return ``None``.

    Factors of one level count take the columns of :func:`projection_columns`, of least ``A3``, then ``A4``:
    four two-level factors in ``L8(2^7)`` take columns 1, 2, 4 and 7, resolution IV, where columns 1 to 4
    alias each main effect with a two-factor interaction. Factors of several level counts take those of
    :func:`_mixed_projection_columns`. ``None`` when some level count has fewer columns than factors, and
    the columns are then assigned in order.
    """
    counts = Counter(needed)
    groups = {levels: [c for c, held in enumerate(free) if held == levels] for levels in counts}
    if any(len(groups[levels]) < n for levels, n in counts.items()):
        return None
    if len(counts) == 1:
        chosen, _ = projection_columns(array[:, groups[needed[0]]], len(needed))
        columns = {needed[0]: [groups[needed[0]][c] for c in chosen]}
    else:
        columns = _mixed_projection_columns(array, groups, counts)
    taken = {levels: iter(columns[levels]) for levels in counts}  # each factor the next column of its count
    return [(next(taken[levels]), 1) for levels in needed]


def _mixed_projection_columns(
    array: np.ndarray, groups: dict[int, list[int]], counts: Counter[int]
) -> dict[int, list[int]]:
    """Return ``counts[s]`` of the columns ``groups[s]`` for each level count ``s``, of least ``A2``, ``A3``, ``A4``.

    ``A3`` and ``A4`` are those of the generalized word-length pattern of Xu and Wu (2001), which for columns
    of several level counts are not ordered by the agreement moments :func:`projection_columns` uses. With
    ``y_c = s_c - 1`` for a column on which two runs agree and ``-1`` where they differ (the sum, over the
    column's orthonormal contrasts, of the product of the two runs' values), ``N^2 A_j`` is the sum, over
    every ordered pair of runs, a run with itself included, of the ``j``-th elementary symmetric polynomial
    of the ``y_c``; Newton's identities give it from the power sums of the ``y_c``. Every set is tried when
    there are few enough (as in :func:`projection_columns`), the first of any tie kept, so a set of the first
    columns of each count that is as good as any is unchanged. Otherwise each start is improved by the best
    exchange of a column for another of its count while that lowers the pattern, and the best result is
    kept. The starts are the first and the last columns of each count, columns chosen one at a time, each
    the best so far, from each of as many first columns as the same work as the exhaustive search allows,
    and as many sets drawn at random with a fixed seed. It can stop short of the best set.
    """
    first, second = np.triu_indices(len(array), 1)
    agree = (array[first] == array[second]).T.astype(float)
    levels = np.array([int(array[:, c].max()) + 1 for c in range(array.shape[1])])
    # Column c adds (s_c - 1)^t to a pair's t-th power sum where the runs agree and (-1)^t where they differ.
    weighted = [((levels - 1) ** t - (-1) ** t)[:, None] * agree for t in range(1, 5)]
    # A run with itself agrees on every column: (s_c - 1)^t to each power sum.
    weighted_self = np.column_stack([(levels - 1) ** t for t in range(1, 5)])

    def keys(sets: list[tuple[int, ...]]) -> np.ndarray:
        """Return ``2 N^2 A2``, ``6 N^2 A3`` and ``24 N^2 A4`` of each set, exact (whole numbers below 2**53).

        ``A2`` is 0 for columns balanced in every pair. It comes first so that a column and a digit of it, which
        are not balanced, are taken together only when no other set will do.
        """
        chosen = np.zeros((len(sets), array.shape[1]))
        np.put_along_axis(chosen, np.array(sets), 1.0, axis=1)
        n_chosen = np.array([len(columns) for columns in sets])[:, None]
        pairs = _symmetric(
            *(np.rint(chosen @ w).astype(np.int64) + n_chosen * (-1) ** t for t, w in enumerate(weighted, 1))
        )
        itself = _symmetric(*(np.rint(chosen @ weighted_self).astype(np.int64).T))
        return np.column_stack(
            [2 * pair.sum(axis=1) + len(array) * own for pair, own in zip(pairs, itself, strict=True)]
        )

    order = sorted(counts)
    combined = [itertools.combinations(groups[s], counts[s]) for s in order]
    n_sets = math.prod(math.comb(len(groups[s]), counts[s]) for s in order)
    if n_sets * len(first) <= _EXHAUSTIVE_COLUMN_SEARCH:
        sets = (tuple(itertools.chain(*parts)) for parts in itertools.product(*combined))
        best: tuple[tuple[int, ...], tuple[int, ...]] | None = None
        while chunk := list(itertools.islice(sets, 2_000)):
            found = keys(chunk)
            i = _least(found)
            if best is None or tuple(found[i]) < best[0]:
                best = (tuple(found[i]), chunk[i])
        chosen = best[1]  # type: ignore[index]  # there is at least one set
    else:
        candidates = [c for s in order for c in groups[s]]
        one_greedy = len(first) * len(candidates) * sum(counts.values())  # a move for each column it adds
        seeds = candidates[: max(1, _EXHAUSTIVE_COLUMN_SEARCH // one_greedy)]
        # Fixed sample: starts of a search for columns, so the same factors take the same columns on every call.
        rng = np.random.default_rng(0)
        starts = [
            tuple(c for s in order for c in groups[s][: counts[s]]),
            tuple(c for s in order for c in groups[s][-counts[s] :]),
            *(_greedy_mixed(seed, groups, counts, levels, keys) for seed in seeds),
            *(tuple(int(c) for s in order for c in rng.choice(groups[s], counts[s], replace=False)) for _ in seeds),
        ]
        chosen = min((_exchanged_mixed(start, groups, levels, keys) for start in starts), key=lambda found: found[1])[0]
    return {s: sorted(c for c in chosen if levels[c] == s) for s in order}


def _symmetric(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> list[np.ndarray]:
    """Return ``2 e2``, ``6 e3`` and ``24 e4`` from the power sums ``p1`` to ``p4`` (Newton's identities)."""
    return [
        p1**2 - p2,
        p1**3 - 3 * p1 * p2 + 2 * p3,
        p1**4 - 6 * p1**2 * p2 + 3 * p2**2 + 8 * p1 * p3 - 6 * p4,
    ]


def _aliasing_key(array: np.ndarray, placed: list[tuple[int, int]], needed: list[int]) -> tuple[int, ...]:
    """Return ``2 N^2 A2``, ``6 N^2 A3`` and ``24 N^2 A4`` of the factors as ``placed``, the key of the column search.

    Each factor's level is ``(level // place) % n`` of its column, and the sums run over every ordered pair of runs,
    a run with itself included, of the ``e2``, ``e3`` and ``e4`` of the ``y_c`` defined there.
    """
    levels = np.column_stack([(array[:, c] // place) % needed[i] for i, (c, place) in enumerate(placed)])
    y = np.where(levels[:, None, :] == levels[None, :, :], np.array(needed) - 1, -1).astype(np.int64)
    return tuple(int(e.sum()) for e in _symmetric(*((y**t).sum(axis=2) for t in range(1, 5))))


def _prime_digits(n_levels: int) -> list[tuple[int, int]]:
    """Return the digits of a column of ``n_levels`` levels, ``(levels, place)``: one per prime factor of its count.

    The largest goes first, at place 1, as :func:`_assign_columns` puts the larger of two factors sharing a column:
    6 levels are a 3-level digit at place 1 and a 2-level digit at place 3, and 4 levels two 2-level digits, at
    places 1 and 2. A prime is one digit, itself.
    """
    primes, rest, p = [], n_levels, 2
    while rest > 1:
        while rest % p == 0:
            rest //= p
            primes.append(p)
        p += 1
    places = itertools.accumulate(sorted(primes, reverse=True), operator.mul, initial=1)
    return list(zip(sorted(primes, reverse=True), places, strict=False))


def _least_aliased_digits(
    array: np.ndarray, needed: list[int], placed: list[tuple[int, int]] | None
) -> list[tuple[int, int]] | None:
    """Return ``placed``, or the least aliased columns with the columns of a composite level count also as their digits.

    A column whose level count is not a prime is also its prime digits (:func:`_prime_digits`), each balanced
    against every other column and the other digits: Taguchi's L18 is ``L18(6^1 3^6)`` with its 6-level column as
    a 2-level and a 3-level column, and each 4-level column of ``L16(4^5)`` is two 2-level columns. The factors
    take the least aliased of the whole columns and the digits (:func:`_least_aliased_columns`), never a column
    with a digit of it (``A2`` above 0), and the result wins when its ``A3``, then ``A4``, is less than that of
    ``placed``: one two-level and three three-level factors in the L18 then alias their main effects with about
    a quarter as much of the two-factor interactions (``A4`` rises, as ``A3`` comes first).
    """
    parts = [_prime_digits(int(array[:, c].max()) + 1) for c in range(array.shape[1])]
    digits = [(c, n, place) for c, held in enumerate(parts) if len(held) > 1 for n, place in held]
    if not digits or placed is None:  # every column is prime; or the array cannot hold the factors, digits or not
        return placed
    best = _aliasing_key(array, placed, needed)
    if not any(best):  # nothing is aliased, so no set does better
        return placed
    view = np.column_stack([array, *((array[:, c] // place) % n for c, n, place in digits)])
    origin = [(c, 1) for c in range(array.shape[1])] + [(c, place) for c, _, place in digits]
    held, counts = Counter(_column_levels(view)), Counter(needed)
    n_sets = math.prod(math.comb(held[levels], n) for levels, n in counts.items())
    # shortcut: a search too large to try every set is not made, so eight 4-level and six 2-level factors in
    # L64(4^21) keep the columns given (a search from many starts took 34 s); a cheaper search would lift it.
    if n_sets * math.comb(len(array), 2) > _EXHAUSTIVE_COLUMN_SEARCH:
        return placed
    found = _least_aliased_columns(view, _column_levels(view), needed)
    if found is None:
        return placed
    candidate = [origin[column] for column, _ in found]
    key = _aliasing_key(array, candidate, needed)
    return candidate if key[0] == 0 and key < best else placed


def _greedy_mixed(
    seed: int,
    groups: dict[int, list[int]],
    counts: Counter[int],
    levels: np.ndarray,
    keys: Callable[[list[tuple[int, ...]]], np.ndarray],
) -> tuple[int, ...]:
    """Return ``counts[s]`` columns of each level count ``s``, added to ``seed`` one at a time, each the best so far."""
    chosen: tuple[int, ...] = (seed,)
    left = counts.copy()
    left[int(levels[seed])] -= 1
    while left.total():
        moves: list[tuple[int, ...]] = [
            (*chosen, c) for s, n in left.items() if n for c in groups[s] if c not in chosen
        ]
        chosen = moves[_least(keys(moves))]
        left[int(levels[chosen[-1]])] -= 1
    return chosen


def _exchanged_mixed(
    start: tuple[int, ...],
    groups: dict[int, list[int]],
    levels: np.ndarray,
    keys: Callable[[list[tuple[int, ...]]], np.ndarray],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return ``start`` improved by the best exchange of a column for another of its level count, and its key."""
    chosen, key = start, tuple(keys([start])[0])
    while True:
        moves = [
            tuple(other if c == leaving else c for c in chosen)
            for leaving in chosen
            for other in groups[int(levels[leaving])]
            if other not in chosen
        ]
        found = keys(moves)
        i = _least(found)
        if tuple(found[i]) >= key:
            return chosen, key
        chosen, key = moves[i], tuple(found[i])


def _arrays_to_try(orthogonal_array: str | None) -> list[str]:
    """Return the stored arrays to try, fewest runs first: every one, or the ones ``orthogonal_array`` names."""
    if orthogonal_array is None:
        return list(ORTHOGONAL_ARRAY_NAMES)
    named = [name for name in ORTHOGONAL_ARRAY_NAMES if orthogonal_array in (name, name.split("(")[0])]
    if not named:
        raise ValueError(
            f"Unknown orthogonal_array={orthogonal_array!r}; give one of {', '.join(ORTHOGONAL_ARRAY_NAMES)}, "
            "or the part before the bracket, such as 'L8'."
        )
    return named


def _column_levels(array: np.ndarray) -> list[int]:
    """Return each column's level count, read from the array.

    Some names do not match their arrays: ``"L27(2^1 3^12)"`` is all three-level, and ``"L36(3^23)"`` has
    eleven two-level columns.
    """
    return [int(array[:, j].max()) + 1 for j in range(array.shape[1])]


def _columns_held(names: list[str]) -> str:
    """Describe the columns of each named array by level count, such as ``"L8(2^7) has 7 of 2 levels"``."""
    described = []
    for name in names:
        counts = Counter(_column_levels(stored_array(name)))
        described.append(
            f"{name} has " + " and ".join(f"{n} of {levels} levels" for levels, n in sorted(counts.items()))
        )
    return "; ".join(described)


def _note_on_the_name(name: str) -> dict[str, str]:
    """Return a ``note`` with the columns an array holds when its name, kept from its source, says otherwise."""
    named = Counter({int(levels): int(count) for levels, count in re.findall(r"(\d+)\^(\d+)", name)})
    if named == Counter(_column_levels(stored_array(name))):
        return {}
    return {"note": f"The name of the array is its source's, and does not describe it: {_columns_held([name])}."}


def dispatch_taguchi(factors: list[Factor], orthogonal_array: str | None = None) -> tuple[np.ndarray, dict]:
    """Generate a Taguchi orthogonal-array design.

    Uses the smallest of the standard arrays that has a column for every factor, or the array
    ``orthogonal_array`` names: two levels for a continuous factor, the number of its ``levels``
    for a categorical factor or a continuous factor given explicit levels. When the array has a
    column of each factor's level count for every factor, the factors take the columns that alias
    least (least ``A3``, then ``A4``, of the generalized word-length pattern; see
    :func:`projection_columns` and :func:`_mixed_projection_columns`): four two-level factors in
    an L8 take columns 1, 2, 4 and 7, resolution IV. Otherwise each factor takes its own column
    (one with its level count, or else one whose levels divide evenly into its own, as a 6-level
    column carries a 3-level factor), in order; the other columns are left unused. When that
    leaves a factor without a column, a column whose level count is a product of two factors'
    counts carries both, as a digit each of its level: the 6-level column of ``L18(6^1 3^6)`` is the 2-level and 3-level
    columns of Taguchi's L18 for one 2-level and seven 3-level factors. Whichever columns these give,
    the least aliased of the whole columns and their prime digits (the 6-level column as a 2-level and
    a 3-level digit, a 4-level column as two 2-level digits) take their place when they alias less
    (:func:`_least_aliased_digits`): one 2-level and three 3-level factors in the L18 then take the
    6-level column's 2-level digit and columns 1, 4 and 5, not columns 0 to 3. The digits are searched
    only when every set of columns and digits can be tried, which depends on the array and on how many
    factors of each level count it holds: eight 4-level and six 2-level factors in ``L64(4^21)`` keep
    the columns found before. The chosen
    columns are checked to be balanced in every pair (strength 2) before use. No center points are added.

    Parameters
    ----------
    factors : list[Factor]
        Continuous factors (two levels, or the values in ``levels``) and categorical factors.
    orthogonal_array : str or None
        The array to use: a name in ``ORTHOGONAL_ARRAY_NAMES``, such as ``"L8(2^7)"``, or the part
        before the bracket, such as ``"L8"``; ``"L16"`` and ``"L32"`` each name two arrays, and the
        first that holds the factors is used. ``None`` takes the smallest array that holds them.

    Returns
    -------
    tuple[np.ndarray, dict]
        Coded design matrix (-1 / +1 for two levels, equally spaced codes otherwise) and
        metadata with the ``orthogonal_array`` and the array ``columns`` used (from 0), a column
        named twice when two factors share it, and a ``note`` when the array's name does not describe it.

    Raises
    ------
    ValueError
        If ``orthogonal_array`` names no stored array, or no array tried has a column for every factor.
    """
    needed = [len(f.levels) if f.levels else 2 for f in factors]
    order = sorted(range(len(factors)), key=lambda i: -needed[i])
    names = _arrays_to_try(orthogonal_array)
    for name in names:  # in order of run count
        array = stored_array(name)
        free = _column_levels(array)
        # The least aliased columns of the factors' level counts; else a column to each factor in order;
        # only when that fails, a column shared by two factors. Then the least aliased of the whole columns
        # and their prime digits (the L18's 6-level column as 2 x 3, a 4-level column as 2 x 2) replace these
        # if they alias less.
        placed = _least_aliased_digits(
            array,
            needed,
            _least_aliased_columns(array, free, needed)
            or _assign_columns(free, needed, order, share=False)
            or _assign_columns(free, needed, order, share=True),
        )
        if placed is None:
            continue
        chosen = [column for column, _ in placed]
        levels = np.column_stack([(array[:, c] // place) % needed[i] for i, (c, place) in enumerate(placed)])
        # Every stored array is strength 2 (tests check it); the check guards edits to the table.
        if _is_strength_two(levels):
            coded = np.column_stack([_taguchi_codes(f, needed[i])[levels[:, i]] for i, f in enumerate(factors)]).astype(
                float
            )
            return coded, {"orthogonal_array": name, "columns": chosen, **_note_on_the_name(name)}
    if orthogonal_array is not None:
        raise ValueError(
            f"orthogonal_array={orthogonal_array!r} has no column for each of the {len(factors)} factors with "
            f"{sorted(needed)} levels: {_columns_held(names)}. Name a larger array, or leave orthogonal_array "
            "unset for the smallest that holds them."
        )
    raise ValueError(
        f"No standard orthogonal array has columns for {len(factors)} factors with {sorted(needed)} levels; "
        "use 'full_factorial' or an optimal design instead."
    )
