"""Fractional factorials from the minimum-aberration table (#620).

pyDOE3's ``fracfact_by_res`` could not build the 2^(3-1), 2^(4-1) or 2^(5-1) half
fractions ("design not possible"), and for 7 to 11 factors at resolution V it
returned resolution IV designs labeled V. Designs up to 11 factors now come from a
table of minimum-aberration generators, and the reported resolution is always the
one the design has: these tests measure it from the runs themselves.
"""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter

import numpy as np
import pytest

from process_improve.experiments import Factor, generate_design
from process_improve.experiments.designs_screening import _MAX_TABULATED_FACTORS, _MIN_ABERRATION, _TABLE_LETTERS
from process_improve.experiments.evaluate import evaluate_design

NAMES = "ABCDEFGHJKLMN"


def _factors(k: int) -> list[Factor]:
    return [Factor(name=name, low=-1, high=1) for name in NAMES[:k]]


def _fraction(k: int, **kwargs: object) -> object:
    return generate_design(_factors(k), design_type="fractional_factorial", n_center_points=0, **kwargs)


def _measured_resolution(coded: np.ndarray) -> int:
    """Return the fewest columns whose elementwise product is constant, found from the runs alone."""
    k = coded.shape[1]
    for size in range(1, k + 1):
        for columns in itertools.combinations(range(k), size):
            product = np.prod(coded[:, list(columns)], axis=1)
            if np.all(product == product[0]):
                return size
    raise AssertionError("The design is not a fraction: no product of columns is constant.")


def _coded(result: object) -> np.ndarray:
    return result.design[list(result.factor_names)].to_numpy(dtype=float)  # type: ignore[attr-defined]


def _word_length_pattern(generator_words: list[int]) -> tuple[int, ...]:
    """Return (A3, A4, ...): how many words of the defining relation have each length.

    Words are bitmasks over the factors; a product of words is their XOR.
    """
    counts: Counter[int] = Counter()
    for size in range(1, len(generator_words) + 1):
        for subset in itertools.combinations(generator_words, size):
            product = 0
            for word in subset:
                product ^= word
            counts[product.bit_count()] += 1
    assert counts[0] == counts[1] == counts[2] == 0, "a word of length 2 or less aliases two main effects"
    return tuple(counts[length] for length in range(3, max(counts) + 1))


def _table_words(k: int, n_runs: int) -> list[int]:
    """Return the generator words of a table entry, e.g. ``E=ABC`` as the bitmask of ABCE."""
    return [sum(1 << _TABLE_LETTERS.index(letter) for letter in g.replace("=", "")) for g in _MIN_ABERRATION[k][n_runs]]


class TestIssueReproducer:
    """The three calls from the issue."""

    def test_five_factors_at_resolution_five(self) -> None:
        result = _fraction(5, resolution=5)
        assert result.n_runs == 16
        assert result.generators == ["E=ABCD"]
        assert result.resolution == 5

    def test_five_factors_by_default(self) -> None:
        result = _fraction(5)
        assert (result.n_runs, result.generators, result.resolution) == (16, ["E=ABCD"], 5)

    def test_four_factors_by_default(self) -> None:
        result = _fraction(4)
        assert (result.n_runs, result.generators, result.resolution) == (8, ["D=ABC"], 4)


@pytest.mark.parametrize(
    ("k", "n_runs", "generator"),
    [
        (3, 4, "C=AB"),
        (4, 8, "D=ABC"),
        (5, 16, "E=ABCD"),
        (6, 32, "F=ABCDE"),
        (7, 64, "G=ABCDEF"),
        (8, 128, "H=ABCDEFG"),
    ],
)
def test_default_is_the_half_fraction(k: int, n_runs: int, generator: str) -> None:
    """Without resolution or generators: 2^(k-1) runs, the last factor the product of the rest."""
    result = _fraction(k)
    assert result.n_runs == n_runs
    assert result.generators == [generator]
    assert result.resolution == k
    assert result.defining_relation == [f"I={NAMES[:k]}"]
    assert _measured_resolution(_coded(result)) == k


#: (k, requested resolution) -> (runs, resolution reached, generators).
_FEWEST_RUNS = {
    (3, 3): (4, 3, ["C=AB"]),
    (4, 3): (8, 4, ["D=ABC"]),
    (4, 4): (8, 4, ["D=ABC"]),
    (5, 3): (8, 3, ["D=AB", "E=AC"]),
    (5, 4): (16, 5, ["E=ABCD"]),
    (5, 5): (16, 5, ["E=ABCD"]),
    (6, 3): (8, 3, ["D=AB", "E=AC", "F=BC"]),
    (6, 4): (16, 4, ["E=ABC", "F=BCD"]),
    (6, 5): (32, 6, ["F=ABCDE"]),
    (7, 3): (8, 3, ["D=AB", "E=AC", "F=BC", "G=ABC"]),
    (7, 4): (16, 4, ["E=ABC", "F=BCD", "G=ACD"]),
    (7, 5): (64, 7, ["G=ABCDEF"]),
    (8, 3): (16, 4, ["E=BCD", "F=ACD", "G=ABC", "H=ABD"]),
    (8, 4): (16, 4, ["E=BCD", "F=ACD", "G=ABC", "H=ABD"]),
    (8, 5): (64, 5, ["G=ABCD", "H=ABEF"]),
}


@pytest.mark.parametrize(("k", "resolution"), sorted(_FEWEST_RUNS))
def test_fewest_runs_that_reach_the_resolution(k: int, resolution: int) -> None:
    """A requested resolution is a minimum: the smallest fraction reaching it is chosen.

    That fraction can do better than asked (five factors at resolution IV get the
    16-run resolution V half fraction, since no 8-run design reaches IV), and the
    result reports what it reaches.
    """
    n_runs, reached, generators = _FEWEST_RUNS[k, resolution]
    result = _fraction(k, resolution=resolution)
    assert result.n_runs == n_runs
    assert result.generators == generators
    assert result.resolution == reached
    assert _measured_resolution(_coded(result)) == reached


#: (A3, A4, ...) of each entry. Each is the minimum over every possible set of
#: generators for that k and run count, found by exhaustive search, so each entry
#: has minimum aberration. The search for 8 and 16 runs is repeated below.
_MIN_WLP = {
    (5, 8): (2, 1),
    (6, 16): (0, 3),
    (6, 8): (4, 3),
    (7, 32): (0, 1, 2),
    (7, 16): (0, 7),
    (7, 8): (7, 7, 0, 0, 1),
    (8, 64): (0, 0, 2, 1),
    (8, 32): (0, 3, 4),
    (8, 16): (0, 14, 0, 0, 0, 1),
    (9, 128): (0, 0, 0, 3),
    (9, 64): (0, 1, 4, 2),
    (9, 32): (0, 6, 8, 0, 0, 1),
    (9, 16): (4, 14, 8, 0, 4, 1),
    (10, 256): (0, 0, 0, 1, 2),
    (10, 128): (0, 0, 3, 3, 1),
    (10, 64): (0, 2, 8, 4, 0, 1),
    (10, 32): (0, 10, 16, 0, 0, 5),
    (10, 16): (8, 18, 16, 8, 8, 5),
    (11, 512): (0, 0, 0, 0, 2, 1),
    (11, 256): (0, 0, 0, 6, 0, 1),
    (11, 128): (0, 0, 6, 6, 2, 1),
    (11, 64): (0, 4, 14, 8, 0, 3, 2),
    (11, 32): (0, 25, 0, 27, 0, 10, 0, 1),
    (11, 16): (12, 26, 28, 24, 20, 13, 4),
}


class TestTable:
    """Every entry of the table is a minimum-aberration fraction."""

    def test_every_run_count_is_listed(self) -> None:
        """Each k up to 11 lists every fraction from the smallest (resolution III) to the quarter fraction.

        The selection returns the half fraction when no entry reaches a resolution; that
        is only right if no smaller fraction is missing. From 12 factors on the table lists
        the fractions of 32, 64 and 128 runs that the search reads when it is too slow to run
        (tests/test_experiments_trade_off.py pins them).
        """
        listed = {k: cells for k, cells in _MIN_ABERRATION.items() if k <= _MAX_TABULATED_FACTORS}
        assert set(_MIN_WLP) == {(k, n) for k, cells in listed.items() for n in cells}
        larger = {k: set(cells) for k, cells in _MIN_ABERRATION.items() if k > _MAX_TABULATED_FACTORS}
        assert larger == {k: ({32} if k <= 25 else set()) | {64, 128} for k in range(12, 51)}
        for k, cells in listed.items():
            smallest = math.ceil(math.log2(k + 1))  # 2^m runs hold at most 2^m - 1 factors
            assert sorted(cells) == [2**m for m in range(smallest, k - 1)], k

    @pytest.mark.parametrize(("k", "n_runs"), sorted(_MIN_WLP))
    def test_entry_is_a_fraction_with_the_minimum_pattern(self, k: int, n_runs: int) -> None:
        entry = _MIN_ABERRATION[k][n_runs]
        p = len(entry)
        assert n_runs == 2 ** (k - p)
        # The derived factors are the last p, and each is a product of base factors only.
        assert [g.split("=")[0] for g in entry] == list(_TABLE_LETTERS[k - p : k])
        assert all(_TABLE_LETTERS.index(letter) < k - p for g in entry for letter in g.split("=")[1])
        assert _word_length_pattern(_table_words(k, n_runs)) == _MIN_WLP[k, n_runs]

    @pytest.mark.parametrize(("k", "n_runs"), [cell for cell in sorted(_MIN_WLP) if cell[1] <= 16])
    def test_small_entries_minimum_by_exhaustive_search(self, k: int, n_runs: int) -> None:
        """Score every set of p interaction columns of the m base factors; none beats the table."""
        m = n_runs.bit_length() - 1
        interactions = [mask for mask in range(1 << m) if mask.bit_count() >= 2]
        best = min(
            _word_length_pattern([base | 1 << (m + j) for j, base in enumerate(chosen)])
            for chosen in itertools.combinations(interactions, k - m)
        )
        assert best == _MIN_WLP[k, n_runs]


class TestReportedMetadata:
    """The result carries the generators, defining relation and resolution of the design."""

    def test_explicit_generators_report_their_resolution(self) -> None:
        result = _fraction(5, generators=["D=AB", "E=AC"])
        assert result.resolution == 3
        assert result.defining_relation == ["I=ABD", "I=ACE", "I=BCDE"]

    def test_negated_generators_carry_their_sign_into_the_defining_relation(self) -> None:
        """D=-AB makes ABD = -1 on every run, and so BCDE = ABD * ACE as well."""
        result = _fraction(5, generators=["D=-AB", "E=AC"])
        assert result.defining_relation == ["I=-ABD", "I=ACE", "I=-BCDE"]
        coded = _coded(result)
        for word in result.defining_relation:
            columns = [NAMES.index(letter) for letter in word.lstrip("I=-")]
            assert np.all(np.prod(coded[:, columns], axis=1) == (-1 if "-" in word else 1))

    def test_generators_short_of_the_requested_resolution_raise(self) -> None:
        """The resolution used to be ignored when generators were given."""
        with pytest.raises(ValueError, match="resolution-3 design, below the resolution=4"):
            _fraction(4, generators=["D=AB"], resolution=4)

    def test_generators_that_reach_the_requested_resolution_are_accepted(self) -> None:
        assert _fraction(4, generators=["D=ABC"], resolution=4).resolution == 4

    def test_fractional_ccd_cube_really_is_resolution_v(self) -> None:
        """A resolution-V cube for 7 factors needs 64 runs.

        pyDOE3 gave a 32-run cube labeled V that was resolution IV, so the CCD's check
        for resolution V passed while two-factor interactions were aliased.
        """
        result = generate_design(
            _factors(7), design_type="ccd", cube="fractional", resolution=5, alpha="face_centered", n_center_points=0
        )
        coded = _coded(result)
        cube = coded[np.all(np.abs(coded) == 1, axis=1)]
        assert cube.shape == (64, 7)
        assert result.n_runs == 64 + 2 * 7
        assert _measured_resolution(cube) == result.resolution == 7


class TestBeyondTheTable:
    """More than 11 factors: a search for the fewest runs that reach the resolution."""

    def test_resolution_iv(self) -> None:
        result = _fraction(12, resolution=4)
        assert result.n_runs == 32
        assert result.resolution == 4
        assert _measured_resolution(_coded(result)) == 4

    @pytest.mark.parametrize(
        ("k", "resolution", "n_runs"),
        [(12, 5, 256), (12, 6, 256), (12, 8, 1024), (13, 5, 256), (16, 5, 256)],
    )
    def test_resolution_v_and_above(self, k: int, resolution: int, n_runs: int) -> None:
        """These requests raised, because pyDOE3's search reached resolution IV only.

        The largest resolution V fraction in 128 runs has 11 factors, so 256 runs is the
        fewest for twelve factors; 2^(16-8) in 256 runs is the classical resolution V design.
        """
        result = _fraction(k, resolution=resolution)
        assert result.n_runs == n_runs
        assert result.resolution >= resolution
        assert _measured_resolution(_coded(result)) == result.resolution

    @pytest.mark.parametrize(("k", "three_letter_words"), [(12, 16), (13, 22), (14, 28), (15, 35)])
    def test_sixteen_runs_have_minimum_aberration(self, k: int, three_letter_words: int) -> None:
        """Twelve to fifteen factors in 16 runs: the fewest three-letter words any 16-run fraction has.

        Every generator set is scored at this size. The search used to stop at the first resolution
        III fraction, which for twelve factors left out three columns that do not form a word and kept
        17 three-letter words; Montgomery's Table X leaves out BC, BD and CD, which do, and keeps 16.
        """
        factors = [Factor(name=name, low=-1, high=1) for name in "ABCDEFGHJKLMNOP"[:k]]
        result = generate_design(factors, design_type="fractional_factorial", resolution=3, n_center_points=0)
        relation = evaluate_design(result, metric="defining_relation")["defining_relation"]  # 2^11 words at 15
        lengths = Counter(len(word.split("=")[1].lstrip("-")) for word in relation)
        assert (result.n_runs, lengths[3]) == (16, three_letter_words)

    def test_the_highest_resolution_at_the_fewest_runs(self) -> None:
        """Sixteen factors need 32 runs; at that size resolution IV is reached, though III was asked for."""
        factors = [Factor(name=f"X{i}", low=-1, high=1) for i in range(16)]
        result = generate_design(factors, design_type="fractional_factorial", resolution=3, n_center_points=0)
        assert (result.n_runs, result.resolution) == (32, 4)
        assert _measured_resolution(_coded(result)) == 4

    def test_too_many_base_factors_raises(self) -> None:
        """Sixty factors at resolution 40 need the half fraction, with more base factors than pyDOE3 names."""
        factors = [Factor(name=f"X{i}", low=-1, high=1) for i in range(60)]
        with pytest.raises(ValueError, match="At most 26 base factors"):
            generate_design(factors, design_type="fractional_factorial", resolution=40, n_center_points=0)

    def test_more_base_factors_than_letters_raises(self) -> None:
        """The half fraction of 28 factors has 27 base factors; pyDOE3 names at most 26."""
        factors = [Factor(name=f"X{i}", low=-1, high=1) for i in range(28)]
        with pytest.raises(ValueError, match="At most 26 base factors"):
            generate_design(factors, design_type="fractional_factorial", n_center_points=0)

    def test_only_the_half_fraction_reaches_a_high_resolution(self) -> None:
        """No quarter fraction of 12 factors passes resolution floor(2 * 12 / 3) = 8."""
        result = _fraction(12, resolution=9)
        assert result.n_runs == 2**11
        assert result.resolution == 12


def _measured_word_lengths(coded: np.ndarray) -> tuple[int, ...]:
    """Return (A3, A4, ...) from the runs alone: products of columns that are constant, by length."""
    k = coded.shape[1]
    counts: Counter[int] = Counter()
    for size in range(3, k + 1):
        for columns in itertools.combinations(range(k), size):
            product = np.prod(coded[:, list(columns)], axis=1)
            counts[size] += bool(np.all(product == product[0]))
    return tuple(counts[length] for length in range(3, max((n for n in counts if counts[n]), default=2) + 1))


class TestBudgetSizesTheFraction:
    """A budget is the fraction's run count: the minimum-aberration fraction of that size (#956)."""

    @pytest.mark.parametrize(("k", "pattern"), [(7, (0, 1, 2)), (8, (0, 3, 4))])
    def test_thirty_two_runs_between_two_resolutions(self, k: int, pattern: tuple[int, ...]) -> None:
        """2^(7-2) and 2^(8-3) need neither resolution IV (16 runs) nor V (64): only a budget asks for them."""
        result = _fraction(k, budget=32)
        assert result.n_runs == 32
        assert _measured_word_lengths(_coded(result))[:3] == pattern

    @pytest.mark.parametrize(
        ("k", "n_runs"),
        [(k, n_runs) for k in range(5, 12) for n_runs in [*_MIN_ABERRATION[k], 2 ** (k - 1)]],
    )
    def test_every_tabulated_size(self, k: int, n_runs: int) -> None:
        """Every size of the table, and the half fraction, has the table's word-length pattern."""
        result = _fraction(k, budget=n_runs)
        expected = (
            _word_length_pattern(_table_words(k, n_runs))
            if n_runs in _MIN_ABERRATION[k]
            else tuple(int(length == k) for length in range(3, k + 1))
        )
        assert result.n_runs == n_runs
        assert _measured_word_lengths(_coded(result)) == expected

    def test_eleven_factors_in_thirty_two_runs(self) -> None:
        """An exhaustive search over the 230,230 generator sets gives A4 = 25 at best, with no word of length 3."""
        assert _measured_word_lengths(_coded(_fraction(11, budget=32)))[:2] == (0, 25)

    def test_a_budget_between_powers_of_two_rounds_down_with_a_warning(self) -> None:
        with pytest.warns(UserWarning, match="40 run.*32 is the largest that fits"):
            result = _fraction(7, budget=40)
        assert result.n_runs == 32

    def test_centre_runs_and_replicates_are_counted(self) -> None:
        """35 runs hold the 32-run fraction and 3 center runs; 32 runs with 3 center runs hold only 16."""
        factors = _factors(7)
        result = generate_design(factors, design_type="fractional_factorial", budget=35, n_center_points=3)
        assert result.n_runs == 35
        with pytest.warns(UserWarning, match="29 run.*after 3 center run"):
            result = generate_design(factors, design_type="fractional_factorial", budget=32, n_center_points=3)
        assert result.n_runs == 16 + 3
        result = _fraction(6, budget=32, n_replicates=2)
        assert result.n_runs == 32

    def test_a_budget_beyond_the_half_fraction_gives_the_half_fraction(self) -> None:
        with pytest.warns(UserWarning, match="half fraction of 5 factors has 16 runs.*full_factorial"):
            result = _fraction(5, budget=100)
        assert result.n_runs == 16

    def test_a_resolution_with_a_budget_is_checked(self) -> None:
        assert _fraction(7, budget=32, resolution=4).n_runs == 32
        with pytest.raises(
            ValueError, match="16-run fraction of 7 factors reaches resolution 4, below the resolution=5"
        ):
            _fraction(7, budget=16, resolution=5)

    def test_a_budget_below_the_smallest_fraction_raises(self) -> None:
        with pytest.raises(ValueError, match=r"smallest such fraction has 8 runs.*plackett_burman"):
            _fraction(7, budget=6)

    def test_a_size_too_large_to_search_names_the_generators(self) -> None:
        with pytest.raises(ValueError, match="Supply the generators"):
            generate_design(
                [Factor(name=f"X{i}", low=-1, high=1) for i in range(12)],
                design_type="fractional_factorial",
                budget=256,
                n_center_points=0,
            )

    def test_more_factors_than_the_search_names_raises(self) -> None:
        """The generator search names 50 factors; a fraction of 51 other than the half needs generators."""
        with pytest.raises(ValueError, match="No minimum-aberration fraction of 51 factors"):
            generate_design(
                [Factor(name=f"X{i}", low=-1, high=1) for i in range(51)],
                design_type="fractional_factorial",
                budget=64,
                n_center_points=0,
            )

    def test_with_generators_the_budget_stays_a_ceiling(self) -> None:
        assert _fraction(4, generators=["D=ABC"], budget=32).n_runs == 8


class TestGeneratorsInDerivedFactors:
    """A generator may name a factor that another derives, as Box and Draper write E = CD with C = AB (#788 A13)."""

    def test_the_design_is_the_one_its_generators_give_in_the_base_factors(self) -> None:
        """E = CD with C = AB is E = ABD: the same runs, the generator reported in the base factors."""
        written = _fraction(5, generators=["C=AB", "E=CD"])
        assert written.generators == ["C=AB", "E=ABD"]
        assert written.design.equals(_fraction(5, generators=["C=AB", "E=ABD"]).design)
        assert written.defining_relation == ["I=ABC", "I=CDE", "I=ABDE"]

    @pytest.mark.parametrize("order", [["E=-ABCD", "F=CDE"], ["F=CDE", "E=-ABCD"]])
    def test_the_signs_multiply_in_either_order(self, order: list[str]) -> None:
        """F = CDE with E = -ABCD is F = -AB, whichever generator is written first; CDEF stays +."""
        design = _fraction(6, generators=order)
        assert sorted(design.generators) == ["E=-ABCD", "F=-AB"]
        assert design.defining_relation == ["I=-ABF", "I=CDEF", "I=-ABCDE"]
        products = design.design[list("ABF")].prod(axis=1), design.design[list("CDEF")].prod(axis=1)
        assert set(products[0]) == {-1}
        assert set(products[1]) == {1}

    def test_a_generator_in_the_base_factors_is_left_as_written(self) -> None:
        """Only a generator that names a derived factor is rewritten: D = CBA keeps its order, as it always did."""
        assert _fraction(4, generators=["D=CBA"]).generators == ["D=CBA"]

    def test_the_resolution_is_read_in_the_base_factors(self) -> None:
        """F = CDE reads as a word of four letters, but with E = ABCD it is F = AB: resolution 3, not the 4 asked."""
        with pytest.raises(ValueError, match="give a resolution-3 design, below the resolution=4"):
            _fraction(6, generators=["E=ABCD", "F=CDE"], resolution=4)


class TestInvalidRequests:
    @pytest.mark.parametrize("generator", ["D=", "D=-"])
    def test_generator_naming_no_factors(self, generator: str) -> None:
        """An empty right-hand side used to reach pyDOE3 and fail there with an IndexError."""
        with pytest.raises(ValueError, match="names no factors"):
            _fraction(4, generators=[generator])

    @pytest.mark.parametrize(
        ("names", "generators", "message"),
        [
            pytest.param(
                ["Temp", "Press", "Cat"],
                ["Cat=TempXyz"],
                "Generator word 'TempXyz' does not resolve to factor names ['Temp', 'Press', 'Cat'].",
                id="unknown-multi-letter-name",
            ),
            pytest.param(
                list("ABCD"), ["DABC"], "Generator 'DABC' must have the form 'D=ABC' (or 'D=-ABC').", id="no-equals"
            ),
            pytest.param(
                list("ABCDE"),
                ["DE=ABC"],
                "Generator 'DE=ABC': the left-hand side must be exactly one factor.",
                id="two-factors-on-the-left",
            ),
            pytest.param(
                list("ABCD"),
                ["D=ABD"],
                "Generator 'D=ABD': the left-hand factor may not appear on the right-hand side.",
                id="left-factor-on-the-right",
            ),
            pytest.param(
                list("ABCDE"),
                ["D=AB", "D=AC"],
                "Generator 'D=AC': factor 'D' is derived more than once.",
                id="derived-twice",
            ),
            pytest.param(
                list("ABCDE"),
                ["D=AE", "E=BD"],
                "Generators ['D=AE', 'E=BD'] cannot be written in the base factors: they derive factors from one "
                "another in a cycle, or from a factor derived in one.",
                id="derived-from-one-another",
            ),
            pytest.param(
                list("ABCDEG"),
                ["G=AD", "D=AE", "E=BD"],
                "Generators ['G=AD', 'D=AE', 'E=BD'] cannot be written in the base factors: they derive factors from "
                "one another in a cycle, or from a factor derived in one.",
                id="derived-from-a-cycle",
            ),
            pytest.param(
                list("ABCDE"),
                ["D=AB", "E=ABD"],
                "Generator 'E=ABD': in the base factors its right-hand side cancels out, so 'E' would stay at "
                "one level.",
                id="cancels-out-in-the-base-factors",
            ),
            pytest.param(
                list("ABCDE"),
                ["D=AB", "E=ABDC"],
                "Generator 'E=ABDC' is 'E=C' in the base factors, so 'E' would be aliased with 'C'.",
                id="one-factor-in-the-base-factors",
            ),
            pytest.param(
                list("ABCDEF"),
                ["D=AB", "E=AC", "F=DBC"],
                "Generator 'F=DBC' is 'F=AC' in the base factors, the right-hand side of 'E=AC', so 'F' would be "
                "aliased with 'E'.",
                id="another-generator-in-the-base-factors",
            ),
        ],
    )
    def test_malformed_generators_are_refused(self, names: list[str], generators: list[str], message: str) -> None:
        """Each generator must derive one new factor from two or more base factors; the message names what is wrong."""
        factors = [Factor(name=name, low=-1, high=1) for name in names]
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            generate_design(factors, design_type="fractional_factorial", generators=generators, n_center_points=0)

    def test_fewer_than_three_factors(self) -> None:
        with pytest.raises(ValueError, match="at least 3 factors"):
            _fraction(2)

    @pytest.mark.parametrize("resolution", [2, 6])
    def test_resolution_out_of_range(self, resolution: int) -> None:
        with pytest.raises(ValueError, match="resolution from 3 to 5"):
            _fraction(5, resolution=resolution)
