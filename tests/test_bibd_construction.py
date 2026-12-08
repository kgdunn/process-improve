"""Constructing balanced incomplete block designs (#1550).

Every design is checked here by its own incidence matrix, not by the module's check: each
treatment in r blocks, each pair together in lambda. The designs of the reference catalogue are
made again, up to a relabelling of treatments and blocks.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import balanced_incomplete_block_design, bibd_analysis
from process_improve.experiments.incomplete_blocks import _feasible_concurrences, _is_bibd, _symmetric_ruled_out
from process_improve.experiments.reference_catalogue import reference_experiments


def blocks_of(runs: pd.DataFrame, treatment: str = "treatment", block: str = "block") -> list[tuple]:
    """Return each block's treatments, sorted, in a sorted list."""
    return sorted(tuple(sorted(group[treatment])) for _, group in runs.groupby(block))


def balance(blocks: list[tuple], treatments: list) -> tuple[set[int], set[int]]:
    """Return the set of replicates and the set of pairwise concurrences."""
    replicates = {sum(t in b for b in blocks) for t in treatments}
    concurrences = {sum(s in b and t in b for b in blocks) for s, t in itertools.combinations(treatments, 2)}
    return replicates, concurrences


def isomorphic(first: list[tuple], second: list[tuple]) -> bool:
    """Say whether a relabelling of the treatments and an order of the blocks turn one design into the other."""
    labels = sorted({t for b in first for t in b})
    targets = sorted({t for b in second for t in b})
    goal = sorted(tuple(sorted(b)) for b in second)
    for image in itertools.permutations(targets):
        relabel = dict(zip(labels, image, strict=True))
        if sorted(tuple(sorted(relabel[t] for t in b)) for b in first) == goal:
            return True
    return False


# --------------------------------------------------------------------------- the reference catalogue
CATALOGUE = [
    ("montgomery-2013", "montgomery-catalyst-bibd", "catalyst", "block"),
    ("montgomery-2013", "montgomery-problem-4-40", "additive", "car"),
    ("montgomery-2013", "montgomery-problem-4-42", "hardwood", "day"),
    ("davies-1956", "davies-tyre-road-test", "Compound", "Tyre"),
    ("davies-1956", "davies-rubber-youden-square", "Material", "Run"),
    ("box-hunter-hunter-1978", "bhh-wear-youden-square", "treatment", "run"),
]


@pytest.mark.parametrize(("source", "name", "treatment", "block"), CATALOGUE)
def test_the_catalogue_s_designs_are_made_up_to_a_relabelling(source, name, treatment, block):
    [entry] = [e for e in reference_experiments(source=source) if e["name"] == name]
    table = pd.DataFrame(entry["runs"]["rows"], columns=entry["runs"]["columns"])
    published = blocks_of(table, treatment, block)
    a, b, k = table[treatment].nunique(), len(published), len(published[0])
    design = balanced_incomplete_block_design(a, k, n_blocks=b, random_state=0)
    assert design["n_blocks"] == b
    assert isomorphic(blocks_of(design["runs"]), published)


# --------------------------------------------------------------------------- each construction
@pytest.mark.parametrize(
    ("a", "k", "n_blocks", "how", "r", "concurrences"),
    [
        (5, 2, None, "every 2-subset of the 5 treatments", 4, 1),
        (6, 3, None, "developed modulo 5 with a fixed point", 5, 2),
        (7, 3, None, "the lines of the projective plane over the field of 2 elements", 3, 1),
        (7, 3, 14, "developed modulo 7", 6, 2),
        (7, 4, None, "the complements of the lines of the projective plane", 4, 2),
        (9, 3, None, "the lines of the affine plane over the field of 3 elements", 4, 1),
        (10, 4, None, "(Bose's mixed differences)", 6, 2),
        (11, 5, None, "the base block (0, 1, 2, 4, 7) developed modulo 11", 5, 2),
        (13, 4, None, "the lines of the projective plane over the field of 3 elements", 4, 1),
        (15, 3, None, "developed modulo 7", 7, 1),
        (16, 4, None, "the lines of the affine plane over the field of 4 elements", 5, 1),
        (21, 5, None, "the lines of the projective plane over the field of 4 elements", 5, 1),
        (25, 4, None, "developed modulo 5 within each of the runs 0-4, 5-9, 10-14, 15-19, 20-24", 8, 1),
        (41, 5, None, "the base blocks (0, 1, 4, 11, 29), (0, 2, 8, 17, 22) developed modulo 41", 10, 1),
        (28, 7, None, "developed modulo 37, less one block and its treatments (a residual design)", 9, 2),
        (6, 3, 30, ", 3 times", 15, 6),
    ],
)
def test_each_construction_gives_a_balanced_design(a, k, n_blocks, how, r, concurrences):
    design = balanced_incomplete_block_design(a, k, n_blocks=n_blocks, random_state=1)
    blocks = blocks_of(design["runs"])
    assert how in design["construction"]
    assert balance(blocks, list(range(1, a + 1))) == ({r}, {concurrences})
    assert all(len(set(block)) == k for block in blocks)
    assert (design["replicates"], design["concurrences"]) == (r, concurrences)
    assert design["n_blocks"] == len(blocks) == a * r // k
    assert design["n_runs"] == len(design["runs"]) == a * r


def test_the_fewest_blocks_are_the_default_and_no_block_repeats():
    """(10, 3) needs lambda = 2 at least, so 30 blocks; a difference family gives them, each block once."""
    design = balanced_incomplete_block_design(10, 3, random_state=2)
    blocks = blocks_of(design["runs"])
    assert design["n_blocks"] == 30
    assert len(set(blocks)) == 30


def test_the_docstring_example():
    design = balanced_incomplete_block_design(7, 3, random_state=1)
    assert design["construction"] == "the lines of the projective plane over the field of 2 elements"


# --------------------------------------------------------------------------- balanced positions
@pytest.mark.parametrize(
    ("source", "name", "treatment", "block", "position"),
    [
        ("davies-1956", "davies-rubber-youden-square", "Material", "Run", "Position"),
        ("box-hunter-hunter-1978", "bhh-wear-youden-square", "treatment", "run", "position"),
    ],
)
def test_the_catalogue_s_youden_squares_are_made_with_their_blocks(source, name, treatment, block, position):
    """Each treatment once in each position, in the published blocks up to a relabelling.

    The positions are not matched to the published ones: one design has Youden squares that no
    relabelling turns into each other (those of five treatments in blocks of four are the two
    kinds of 5 x 5 Latin square with a column removed), and all of them estimate the treatments
    alike, as the positions are orthogonal to the treatments.
    """
    [entry] = [e for e in reference_experiments(source=source) if e["name"] == name]
    table = pd.DataFrame(entry["runs"]["rows"], columns=entry["runs"]["columns"])
    assert set(table.groupby([treatment, position]).size()) == {1}, "the published design is a Youden square"
    published = blocks_of(table, treatment, block)
    design = balanced_incomplete_block_design(table[treatment].nunique(), len(published[0]), balanced_positions=True)
    assert "as a Youden square: each treatment once in each position" in design["construction"]
    assert set(design["runs"].groupby(["treatment", "position"]).size()) == {1}
    assert isomorphic(blocks_of(design["runs"]), published)


@pytest.mark.parametrize(
    ("a", "k", "n_blocks", "times"), [(7, 4, None, 1), (6, 3, None, 5), (10, 4, None, 3), (9, 3, 36, 4)]
)
def test_balanced_positions_put_each_treatment_equally_often_in_each_position(a, k, n_blocks, times):
    """The default is the fewest blocks that are a multiple of a: 30 for six treatments in blocks of three."""
    design = balanced_incomplete_block_design(a, k, n_blocks=n_blocks, balanced_positions=True, random_state=5)
    runs = design["runs"]
    assert list(runs.columns) == ["RunOrder", "block", "position", "treatment"]
    assert design["n_blocks"] == a * times
    assert set(runs.groupby(["treatment", "position"]).size()) == {times}
    assert runs.groupby(["treatment", "position"]).size().size == a * k
    assert runs.groupby("block")["position"].apply(list).map(lambda p: p == list(range(1, k + 1))).all()
    assert balance(blocks_of(runs), list(range(1, a + 1))) == ({design["replicates"]}, {design["concurrences"]})


def test_balanced_positions_need_a_multiple_of_the_treatments_in_blocks():
    with pytest.raises(ValueError, match="multiple of the 6 treatments, so each fills each position equally often; 20"):
        balanced_incomplete_block_design(6, 3, n_blocks=20, balanced_positions=True)
    with pytest.raises(ValueError, match="in at most 2000 blocks, each treatment equally often in each position"):
        balanced_incomplete_block_design(23, 5, balanced_positions=True)


# --------------------------------------------------------------------------- the randomization
def test_the_randomization_relabels_reorders_and_is_reproducible():
    first = balanced_incomplete_block_design(13, 4, random_state=7)["runs"]
    again = balanced_incomplete_block_design(13, 4, random_state=7)["runs"]
    other = balanced_incomplete_block_design(13, 4, random_state=8)["runs"]
    pd.testing.assert_frame_equal(first, again)
    assert not first.equals(other)
    assert list(first.columns) == ["RunOrder", "block", "treatment"]
    assert first["RunOrder"].tolist() == list(range(1, 53))
    assert first["block"].tolist() == sorted(first["block"]), "the blocks come in turn"
    assert balance(blocks_of(other), list(range(1, 14))) == ({4}, {1})
    small = [balanced_incomplete_block_design(7, 3, random_state=seed)["runs"] for seed in (1, 2)]
    assert isomorphic(blocks_of(small[0]), blocks_of(small[1])), "the same design, relabelled"


def test_the_runs_feed_bibd_analysis():
    design = balanced_incomplete_block_design(6, 3, random_state=3)
    runs = design["runs"].assign(y=np.random.default_rng(3).normal(size=design["n_runs"]))
    found = bibd_analysis(runs, "treatment", "block", "y")
    keys = ("n_treatments", "n_blocks", "block_size", "replicates", "concurrences", "n_runs")
    assert tuple(found[key] for key in keys) == tuple(design[key] for key in keys) == (6, 10, 3, 5, 2, 30)


# --------------------------------------------------------------------------- refusals
@pytest.mark.parametrize(
    ("arguments", "match"),
    [
        ((2, 2), "at least 3 treatments, not 2"),
        ((5, 1), "block_size must be from 2 to 4, not 1"),
        ((5, 5), "block_size must be from 2 to 4, not 5"),
        ((5.0, 2), "n_treatments must be a whole number, not 5.0"),
        ((5, True), "block_size must be a whole number, not True"),
        ((5, 2, 10.5), "n_blocks must be a whole number"),
        ((7, 3, 8), r"b k = a r has no whole r: 8 blocks of 3 are 24 runs, not a multiple of 7"),
        ((8, 4, 6), r"lambda \(a - 1\) = r \(k - 1\) has no whole lambda: each treatment in r = 3 blocks"),
        ((16, 6, 8), r"Fisher's inequality b >= a fails: 8 blocks for 16 treatments"),
        ((22, 7, 22), r"No such design exists: .* k - lambda = 5 to be a square \(Bruck, Ryser and Chowla\)"),
        ((43, 7, 43), r"needs x\^2 = 6y\^2 - z\^2 to have a solution in integers not all zero, and it has none"),
        ((15, 5, 21), r"residual of a symmetric design of 22 treatments in blocks of 7 \(Hall and Connor\)"),
        (
            (21, 6, 28),
            r"symmetric design of 29 treatments in blocks of 8 \(Hall and Connor\), .* x\^2 = 6y\^2 \+ 2z\^2",
        ),
        ((15, 10, 21), r"its complement, in blocks of 5, would be a design, and r = k \+ lambda"),
        (
            (46, 6, 69),
            r"No such design exists: 46 treatments in blocks of 6 .* \(Houghten, Thiel, Janssen and Lam, 2001",
        ),
        ((46, 40, 69), r"its complement, in blocks of 6, would be a design, and 46 treatments in blocks of 6"),
        ((111, 100, 111), r"complement, in blocks of 11, would be a design, and a projective plane of order 10"),
        ((100, 90, 110), r"complement, in blocks of 10, would be a design, and r = k \+ lambda .* projective plane"),
        ((22, 8, 33), r"No such design exists: 22 treatments in 33 blocks of 8 .* \(Bilous, Lam, Thiel"),
        ((22, 14, 33), r"its complement, in blocks of 8, would be a design, and 22 treatments in 33 blocks of 8"),
        ((111, 11, 111), r"No such design exists: a projective plane of order 10, .* \(Lam, Thiel and Swiercz, 1989"),
        (
            (100, 10, 110),
            r"symmetric design of 111 treatments in blocks of 11 \(Hall and Connor\), and a projective plane",
        ),
        (
            (24, 4, 138),
            (
                r"No construction here gives 24 treatments in blocks of 4 in 138 blocks; the necessary conditions "
                r"hold, so the design may still exist\. The smallest built has 414 blocks \(lambda = 9\)\.$"
            ),
        ),
        ((23, 5, 253), r"No construction here gives 23 treatments in blocks of 5 in 253 blocks; .* may still exist\.$"),
        ((24, 20, 138), r"No construction here gives 24 treatments in blocks of 20 in 138 blocks"),
    ],
)
def test_a_design_that_cannot_be_made_is_refused_with_the_reason(arguments, match):
    with pytest.raises(ValueError, match=match):
        balanced_incomplete_block_design(*arguments)


def test_a_size_known_not_to_exist_is_skipped_by_default():
    """46 treatments in blocks of 6 with lambda = 1 does not exist, so the default looks at lambda = 2 and up."""
    assert _feasible_concurrences(46, 6)[0] == 2
    assert _feasible_concurrences(22, 8)[:2] == [8, 12]  # 22 in blocks of 8 skips lambda = 4


def test_no_design_ruled_out_is_tried_by_default():
    """Lambda = 2 is ruled out for 15 treatments in blocks of 5, so the default goes on to lambda = 4."""
    design = balanced_incomplete_block_design(15, 5, random_state=4)
    assert (design["n_blocks"], design["concurrences"]) == (42, 4)
    assert balance(blocks_of(design["runs"]), list(range(1, 16))) == ({14}, {4})


# --------------------------------------------------------------------------- the existence theorems
def _sum_of_two_squares(n: int) -> bool:
    return any(math.isqrt(n - x * x) ** 2 == n - x * x for x in range(math.isqrt(n) + 1))


@pytest.mark.parametrize("order", range(2, 40))
def test_bruck_ryser_chowla_rules_out_the_projective_planes_it_should(order):
    """A plane of order n is ruled out exactly when n is 1 or 2 modulo 4 and not a sum of two squares."""
    v = order * order + order + 1
    expected = order % 4 in (1, 2) and not _sum_of_two_squares(order)
    assert (_symmetric_ruled_out(v, order + 1, 1) is not None) == expected


@pytest.mark.parametrize(
    "design",
    [
        (7, 3, 1),
        (11, 5, 2),
        (15, 7, 3),
        (16, 6, 2),
        (19, 9, 4),
        (23, 11, 5),
        (25, 9, 3),
        (31, 10, 3),
        (36, 15, 6),
        (37, 9, 2),
        (40, 13, 4),
        (45, 12, 3),
        (56, 11, 2),
        (79, 13, 2),
    ],
)
def test_bruck_ryser_chowla_allows_symmetric_designs_that_exist(design):
    assert _symmetric_ruled_out(*design) is None


@pytest.mark.parametrize("design", [(22, 7, 2), (29, 8, 2), (43, 7, 1), (46, 10, 2)])
def test_bruck_ryser_chowla_rules_out_these_symmetric_designs(design):
    assert _symmetric_ruled_out(*design) is not None


def test_the_check_refuses_blocks_that_are_not_a_design():
    assert _is_bibd([(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)], 4, 3, 2)
    assert not _is_bibd([(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2)], 4, 3, 2), "a block of the wrong size"
    assert not _is_bibd([(0, 1, 2), (0, 1, 3), (0, 2, 3), (0, 1, 2)], 4, 3, 2), "pairs together unequally often"


@pytest.mark.parametrize(
    ("a", "k", "n_blocks", "ending", "distinct"),
    [
        (25, 4, 700, "developed modulo 25, 7 times", 100),  # lambda = 2 seven times, not lambda = 1 fourteen
        (41, 5, 656, "developed modulo 41, 8 times", 82),  # one count of repeats, not "2 times, 2 times, 2 times"
    ],
)
def test_a_repeated_design_is_the_one_with_the_most_blocks_repeated_the_fewest_times(a, k, n_blocks, ending, distinct):
    design = balanced_incomplete_block_design(a, k, n_blocks=n_blocks, random_state=0)
    assert design["construction"].endswith(ending)
    assert len(set(blocks_of(design["runs"]))) == distinct
