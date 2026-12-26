"""What the blocks of a two-level factorial confound, recomputed from the run sheet with numpy alone (#1987).

The oracle is the fraction of an effect's sum of squares that the ``Block`` column explains: the R^2 of a least
squares fit of the effect's column on one indicator a block. ``metadata["blocking"]`` must name every effect for
which it is not zero, and no other.
"""

from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import Factor, augment_design, evaluate_design, generate_design
from process_improve.experiments.factor import DesignResult

#: The fraction of a sum of squares under which it is rounding error.
ROUNDING = 1e-12


def _factors(k: int, categorical: int = 0) -> list[Factor]:
    """Return ``k`` factors A, B, C, ... (without I), the last ``categorical`` of them with two labels."""
    names = "ABCDEFGHJKLMNOPQRSTUVWXYZ"[:k]
    numeric = [Factor(name=name, low=-1, high=1) for name in names[: k - categorical]]
    return numeric + [Factor(name=name, type="categorical", levels=["hi", "lo"]) for name in names[k - categorical :]]


def _design(k: int, design_type: str = "full_factorial", categorical: int = 0, **options: object) -> DesignResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return generate_design(_factors(k, categorical), design_type, **options)  # type: ignore[arg-type]


def _coded(result: DesignResult) -> np.ndarray:
    return np.column_stack(
        [
            result.design[name].map({"hi": -1.0, "lo": 1.0}) if result.design[name].dtype.kind not in "fi"
            else result.design[name]
            for name in result.factor_names
        ]
    ).astype(float)  # fmt: skip


def _centers(result: DesignResult, runs: np.ndarray, categorical: int) -> np.ndarray:
    return np.all(runs[:, : runs.shape[1] - categorical] == 0, axis=1)


def _explained(runs: np.ndarray, blocks: np.ndarray, orders: int) -> dict[str, float]:
    """Return the fraction of each effect's sum of squares that the blocks explain, up to ``orders`` factors."""
    names = "ABCDEFGHJKLMNOPQRSTUVWXYZ"
    indicators = (blocks[:, None] == np.unique(blocks)).astype(float)
    found = {}
    for size in range(1, orders + 1):
        for columns in itertools.combinations(range(runs.shape[1]), size):
            effect = np.prod(runs[:, columns], axis=1)
            effect = effect - effect.mean()
            total = float(effect @ effect)
            if total < ROUNDING * len(runs):
                continue  # constant: in the fraction's defining relation
            residual = effect - indicators @ np.linalg.lstsq(indicators, effect, rcond=None)[0]
            found["".join(names[j] for j in columns)] = 1.0 - float(residual @ residual) / total
    return found


def _named(result: DesignResult) -> set[str]:
    """Return every effect the metadata says is lost to the blocks, aliases included."""
    blocking = result.metadata["blocking"]
    return set(blocking["confounded_with"]).union(*blocking.get("aliases", {}).values())


CASES = [
    *(dict(k=k, n_blocks=b) for k, b in [(3, 2), (3, 4), (4, 2), (4, 4), (5, 4), (5, 8), (6, 8), (6, 16)]),
    *(dict(k=k, design_type="fractional_factorial", n_blocks=b) for k, b in [(4, 2), (5, 2), (5, 4), (6, 4), (7, 8)]),
    dict(k=7, design_type="fractional_factorial", generators=["F=ABCD", "G=ABDE"], n_blocks=4),
    # Replicated: whole replicates first, for any number of them.
    *(dict(k=3, n_replicates=r, n_blocks=r) for r in (2, 3, 4, 5)),
    *(dict(k=3, n_replicates=r, n_blocks=b) for r, b in [(2, 4), (4, 2), (3, 2), (3, 6), (6, 4), (6, 3), (3, 12)]),
    dict(k=5, design_type="fractional_factorial", n_replicates=2, n_blocks=8),
    dict(k=5, design_type="fractional_factorial", n_replicates=3, n_blocks=3),
    # A categorical factor has a level in the center runs.
    *(dict(k=4, categorical=c, n_blocks=b, n_center_points=n) for c in (1, 2, 3) for b in (2, 4) for n in (0, 3, 4, 5)),
    dict(k=4, categorical=1, n_blocks=3, n_replicates=3),
    dict(k=5, categorical=1, design_type="fractional_factorial", n_blocks=2),
    dict(k=3, categorical=3, n_blocks=2),
]


@pytest.mark.parametrize("case", CASES, ids=lambda case: " ".join(f"{k}={v}" for k, v in case.items()))
def test_the_metadata_names_every_effect_the_blocks_explain_and_no_other(case: dict) -> None:
    result = _design(**case)
    runs, blocks = _coded(result), result.design["Block"].to_numpy()
    k, categorical = case["k"], case.get("categorical", 0)
    centers = _centers(result, runs, categorical) if categorical < k else np.zeros(len(runs), dtype=bool)
    assert sorted(set(blocks)) == list(range(1, case["n_blocks"] + 1))
    sizes = np.bincount(blocks)[1:]
    assert sizes.max() - sizes.min() <= 1
    # Center runs are 0 in every effect with a numeric factor; on the others, an effect is lost or it is clear.
    lost = _explained(runs[~centers], blocks[~centers], k)
    assert {name for name, fraction in lost.items() if fraction > ROUNDING} == _named(result)
    assert all(fraction == pytest.approx(1.0) for name, fraction in lost.items() if name in _named(result))
    # Over every run, the center runs add a little of the categorical factors' effects. A word of the defining
    # relation, constant on the other runs, is no effect: it is the mean.
    over_all = _explained(runs, blocks, k)
    partly = {n: f for n, f in over_all.items() if f > ROUNDING and n in lost and n not in _named(result)}
    assert result.metadata["blocking"].get("partly_confounded_with", {}) == pytest.approx(partly)
    assert max(partly.values(), default=0.0) < 0.1


@pytest.mark.parametrize("n_replicates", [2, 3, 4, 5, 7])
def test_as_many_blocks_as_replicates_confound_nothing(n_replicates: int) -> None:
    """The randomized complete block design: four replicates in four blocks lost AB, AC and BC; three were refused."""
    result = _design(3, n_replicates=n_replicates, n_blocks=n_replicates)
    blocking = result.metadata["blocking"]
    assert (blocking["method"], blocking["generators"], blocking["confounded_with"]) == ("whole_replicates", [], [])
    for _, block in result.design.groupby("Block"):
        corners = block[block["A"] != 0][["A", "B", "C"]]
        assert len(corners) == len(corners.drop_duplicates()) == 8


def test_two_replicates_in_four_blocks_lose_the_three_factor_interaction_alone() -> None:
    assert _design(3, n_replicates=2, n_blocks=4).metadata["blocking"]["confounded_with"] == ["ABC"]


def test_blocks_that_no_replicates_and_halvings_make_are_refused() -> None:
    message = r"2, 4, 8, \.\.\. blocks; got n_blocks=6\. With 4 replicates, also a divisor of 4, alone or times these\."
    with pytest.raises(ValueError, match=message):
        _design(3, n_replicates=4, n_blocks=6)


@pytest.mark.parametrize(
    ("k", "options"),
    [
        (4, {"categorical": 1, "n_blocks": 3}),
        (3, {"categorical": 2, "n_blocks": 5, "n_center_points": 4}),
        (3, {"categorical": 3, "n_blocks": 2, "n_center_points": 2}),
        (16, {"design_type": "fractional_factorial", "budget": 32, "n_center_points": 0, "n_blocks": 3}),
    ],
)
def test_a_two_level_design_blocked_by_exchange_says_what_it_loses(k: int, options: dict) -> None:
    """No interactions split these designs so: the exchange does, and ``confounded_with: []`` was all it said."""
    result = _design(k, **options)
    blocking = result.metadata["blocking"]
    assert blocking["method"] == "exchange"
    runs, blocks = _coded(result), result.design["Block"].to_numpy()
    centers = np.any(runs == 0, axis=1)
    orders = k if k <= 8 else 2
    effects = _explained(runs[~centers], blocks[~centers], orders)  # a constant word is the mean
    explained = {n: f for n, f in _explained(runs, blocks, orders).items() if n in effects and f > ROUNDING}
    full = {name for name, fraction in explained.items() if fraction > 1 - ROUNDING}
    assert set(blocking["confounded_with"]) == full
    assert blocking["partly_confounded_with"] == pytest.approx({n: f for n, f in explained.items() if n not in full})
    assert blocking["partly_confounded_with"]


#: Calls in which an exchange loses less than one set of words does: it balances a block with the center runs at
#: a categorical factor's levels, and need not split every replicate alike.
EXCHANGE_LOSES_LESS = [
    dict(k=2, n_blocks=2, n_center_points=4),
    dict(k=4, n_blocks=4, n_center_points=4, n_replicates=3),
    dict(k=6, design_type="fractional_factorial", budget=27, n_replicates=3, n_blocks=2, n_center_points=3),
]


def _lost_in_sum(result: DesignResult) -> tuple[float, float]:
    """Return what the blocks explain of the main effects, and of the two-factor interactions, summed."""
    explained = _explained(_coded(result), result.design["Block"].to_numpy(), 2)
    main = sum(fraction for name, fraction in explained.items() if len(name) == 1)
    return main, sum(explained.values()) - main


@pytest.mark.parametrize("case", EXCHANGE_LOSES_LESS, ids=lambda case: " ".join(f"{k}={v}" for k, v in case.items()))
def test_center_runs_at_a_categorical_factor_s_levels_keep_the_blocks_that_lose_less(case: dict) -> None:
    """Blocking such a design by its words alone gave two-factor interactions to the blocks that an exchange keeps.

    The words are those of the same design without center runs, given back as ``block_generators``. The default
    blocks lose no more of the main effects than those, and less of the two-factor interactions: nothing where the
    words lost AB (0.5 of it over all runs) and BC (0.92), and 0.3 in sum where they lost 2.7.
    """
    words = _design(categorical=1, **{**case, "n_center_points": 0}).metadata["blocking"]["generators"]
    by_words, default = _design(categorical=1, **case, block_generators=words), _design(categorical=1, **case)
    assert (by_words.metadata["blocking"]["method"], default.metadata["blocking"]["method"]) == (
        "confounding",
        "exchange",
    )
    (main_words, pairs_words), (main, pairs) = _lost_in_sum(by_words), _lost_in_sum(default)
    assert main <= main_words + ROUNDING
    assert pairs < pairs_words - 0.4
    assert pairs < 0.35
    # What the exchange's blocks do lose is named, with its fraction.
    runs, blocks = _coded(default), default.design["Block"].to_numpy()
    centers = np.any(runs == 0, axis=1)
    effects = _explained(runs[~centers], blocks[~centers], case["k"])  # a constant word is the mean
    explained = {n: f for n, f in _explained(runs, blocks, case["k"]).items() if n in effects and f > ROUNDING}
    assert default.metadata["blocking"]["confounded_with"] == []
    assert default.metadata["blocking"].get("partly_confounded_with", {}) == pytest.approx(explained)


def test_words_that_lose_a_main_effect_s_worth_less_are_kept_over_the_exchange() -> None:
    """Sixteen runs in eight blocks: the words keep every main effect clear, where an exchange loses up to 0.45 of one.

    The exchange loses less of the two-factor interactions there, so it is the main effects that decide.
    """
    result = _design(4, categorical=1, n_blocks=8)
    assert result.metadata["blocking"]["method"] == "confounding"
    explained = _explained(_coded(result), result.design["Block"].to_numpy(), 1)
    assert max(explained.values()) < 0.06


def test_the_alias_warning_is_of_the_blocks_that_are_kept() -> None:
    """The words of this fraction alias AF, BE and CD with the blocks; the exchange's blocks, which are kept, do not."""
    factors = _factors(6, categorical=1)
    options = dict(budget=27, n_replicates=3, n_center_points=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        generate_design(factors, "fractional_factorial", n_blocks=2, **options)
    with pytest.warns(UserWarning, match="aliases with two-factor interactions"):
        generate_design(factors, "fractional_factorial", block_generators=["ABCDEF"], **options)
    # Words that are kept warn once, at the caller's line: a half fraction of four factors, one center run.
    with pytest.warns(UserWarning, match="aliases with two-factor interactions") as raised:
        kept = generate_design(_factors(4, categorical=1), "fractional_factorial", n_blocks=2, n_center_points=1)
    assert kept.metadata["blocking"]["method"] == "confounding"
    assert [w.filename for w in raised if "aliases with two-factor" in str(w.message)] == [__file__]


def test_generators_given_split_every_replicate() -> None:
    """The words a user gives are the ones confounded, replicated or not."""
    result = _design(3, n_replicates=2, n_blocks=2, block_generators=["AB"])
    assert result.metadata["blocking"]["confounded_with"] == ["AB"]


def test_the_blocks_of_a_factorial_with_a_categorical_factor_can_be_given() -> None:
    """Center runs made such a design irregular, and its block generators were refused as not those of a factorial."""
    result = _design(4, categorical=1, block_generators=["ABCD"])
    assert result.metadata["blocking"]["confounded_with"] == ["ABCD"]


def test_three_level_factors_are_not_taken_for_center_runs() -> None:
    """The runs with a three-level factor at its middle are ordinary runs, beside a categorical factor too."""
    factors = [Factor(name="A", low=-1, high=1, levels=[-1, 0, 1]), *_factors(3, 2)[1:]]
    result = generate_design(factors, "full_factorial", n_blocks=2, n_center_points=0)
    assert result.metadata["blocking"]["method"] == "exchange"
    with pytest.raises(ValueError, match="needs a regular two-level factorial"):
        generate_design(factors, "full_factorial", block_generators=["BC"], n_center_points=0)


@pytest.mark.parametrize(("k", "n_runs", "n_blocks"), [(16, 32, 2), (17, 64, 4), (20, 32, 2), (24, 64, 8)])
def test_sixteen_factors_and_more_are_blocked_by_confounding(k: int, n_runs: int, n_blocks: int) -> None:
    """Past 15 factors a regular fraction was blocked by exchange, with half of many interactions lost unsaid."""
    result = _design(k, "fractional_factorial", budget=n_runs, n_blocks=n_blocks, n_center_points=0)
    explained = _explained(_coded(result), result.design["Block"].to_numpy(), 2)
    assert {round(fraction, 9) for fraction in explained.values()} <= {0.0, 1.0}
    lost = {name for name, fraction in explained.items() if fraction > ROUNDING}
    assert lost == {name for name in _named(result) if len(name) <= 2}
    assert min(len(name) for name in _named(result)) == 2  # no main effect


def test_sixteen_factors_take_the_generators_given() -> None:
    result = _design(16, "fractional_factorial", budget=32, n_center_points=0, block_generators=["AB"])
    assert result.metadata["blocking"]["confounded_with"] == ["AB"]
    explained = _explained(_coded(result), result.design["Block"].to_numpy(), 2)
    assert explained["AB"] == pytest.approx(1.0)


def test_one_word_names_a_block_contrast_of_a_long_defining_relation() -> None:
    """Twenty factors in 32 runs have 32,767 defining words: the shortest word names a contrast, not the longest."""
    result = _design(20, "fractional_factorial", budget=32, n_center_points=0, n_blocks=2)
    [word] = result.metadata["blocking"]["confounded_with"]
    assert len(word) == 2
    with pytest.raises(ValueError, match="confound the main effect"):
        _design(20, "fractional_factorial", budget=32, n_center_points=0, block_generators=["ABG"])


#: Effects chosen to generate the blocks of a 2^k factorial, as Montgomery, Design and Analysis of Experiments,
#: 8th edition (2013), Table 7.9, suggests them: the rows the reference catalogue quotes in its case
#: ``montgomery-blocking-arrangements``. For 2^7 in 8 blocks the table's column of confounded interactions lists
#: other words (ABC, DEF, AFG, ...) than these generators give; the generators are the stronger set.
SUGGESTED = {
    (3, 2): ["ABC"],
    (3, 4): ["AB", "AC"],
    (4, 2): ["ABCD"],
    (4, 4): ["ABC", "ACD"],
    (4, 8): ["AB", "BC", "CD"],
    (5, 2): ["ABCDE"],
    (5, 4): ["ABC", "CDE"],
    (5, 8): ["ABE", "BCE", "CDE"],
    (5, 16): ["AB", "AC", "CD", "DE"],
    (6, 2): ["ABCDEF"],
    (6, 4): ["ABCF", "CDEF"],
    (6, 8): ["ABEF", "ABCD", "ACE"],
    (6, 16): ["ABF", "ACF", "BDF", "DEF"],
    (7, 2): ["ABCDEFG"],
    (7, 4): ["ABCFG", "CDEFG"],
    (7, 8): ["ABCD", "CDEF", "ADFG"],
    (7, 16): ["ABCD", "EFG", "CDE", "ADG"],
}


def _products(words: list[str]) -> list[str]:
    products = {""}
    for word in words:
        products |= {"".join(sorted(set(p) ^ set(word))) for p in products}
    return sorted(products - {""})


@pytest.mark.parametrize(("k", "n_blocks"), SUGGESTED)
def test_the_blocks_are_as_good_as_the_published_ones(k: int, n_blocks: int) -> None:
    """They confound no more two-factor interactions, then no more of three factors, and so on, than Table 7.9's.

    The words themselves can differ: the factors of a full factorial are interchangeable, and in some cases
    the longer words of the library's choice are longer.
    """
    chosen = _design(k, n_blocks=n_blocks, n_center_points=0).metadata["blocking"]["confounded_with"]
    printed = _products(SUGGESTED[k, n_blocks])
    assert len(chosen) == len(printed) == n_blocks - 1
    ours, theirs = ([sum(len(w) == size for w in words) for size in range(1, k + 1)] for words in (chosen, printed))
    assert ours[0] == theirs[0] == 0
    assert ours <= theirs


def _fewest_interactions(runs: np.ndarray, n_blocks: int) -> int:
    """Return the fewest two-factor interactions any blocks with clear main effects confound, by trying them all.

    A column of the fraction is written as the set of its runs at -1, the first run's sign taken out.
    """
    minus = [frozenset(np.flatnonzero(column != column[0]).tolist()) for column in runs.T]
    columns = {frozenset()}
    for column in minus:
        columns |= {c ^ column for c in columns}
    pairs = [a ^ b for a, b in itertools.combinations(minus, 2)]
    held = {column: pairs.count(column) for column in columns}
    clear = [column for column in columns if column and column not in minus]
    fewest = math.inf
    for chosen in itertools.combinations(clear, n_blocks.bit_length() - 1):
        span = {frozenset()}
        for column in chosen:
            span |= {c ^ column for c in span}
        if len(span) == n_blocks and span.isdisjoint(minus):
            fewest = min(fewest, sum(held[column] for column in span if column))
    return int(fewest)


@pytest.mark.parametrize(
    ("k", "n_runs", "n_blocks", "fewest"),
    [(10, 32, 2, 2), (10, 16, 2, 4), (8, 32, 8, 8), (8, 16, 2, 4), (9, 32, 4, None), (11, 32, 4, None)],
)
def test_a_fraction_s_blocks_confound_the_fewest_interactions(
    k: int, n_runs: int, n_blocks: int, fewest: int | None
) -> None:
    """Ten factors in 32 runs and 2 blocks lost 5 interactions, where 2 will do: alias classes were counted."""
    result = _design(k, "fractional_factorial", budget=n_runs, n_blocks=n_blocks, n_center_points=0)
    runs = _coded(result)
    explained = _explained(runs, result.design["Block"].to_numpy(), 2)
    lost = [name for name, fraction in explained.items() if fraction > ROUNDING]
    assert len(lost) == _fewest_interactions(runs, n_blocks)
    assert fewest is None or len(lost) == fewest


def test_blocks_added_to_a_replicated_design_hold_whole_replicates() -> None:
    """``augment_design(..., "add_blocks")`` shares the code, with the runs in any order."""
    base = _design(3, n_replicates=3, n_center_points=0, random_state=5).design[["A", "B", "C"]]
    result = augment_design(base, "add_blocks", n_additional_runs=3)
    assert result["confounded_with"] == []
    assert "3 blocks of whole replicates: no effect is confounded" in result["explanation"]
    blocks = np.array([row["Block"] for row in result["augmented_design"]])
    explained = _explained(base.to_numpy(dtype=float), blocks, 3)
    assert max(explained.values()) < ROUNDING


def test_blocks_added_to_a_three_level_design_are_chosen_by_exchange() -> None:
    grid = np.array(list(itertools.product([-1.0, 0.0, 1.0], repeat=2)))
    result = augment_design(pd.DataFrame(np.vstack([grid, grid]), columns=["A", "B"]), "add_blocks", random_state=0)
    assert "2 blocks by exchange, keeping the quadratic model" in result["explanation"]
    assert "partly_confounded_with" not in result


def test_blocks_added_to_an_irregular_two_level_design_say_what_they_lose() -> None:
    """Twelve Plackett-Burman runs in two blocks: no interaction splits them, and each loses a part of some."""
    base = _design(5, "plackett_burman", budget=12, n_center_points=0).design[list("ABCDE")]
    result = augment_design(base, "add_blocks", random_state=0)
    blocks = np.array([row["Block"] for row in result["augmented_design"]])
    explained = {n: f for n, f in _explained(base.to_numpy(dtype=float), blocks, 5).items() if f > ROUNDING}
    named = result["partly_confounded_with"] | dict.fromkeys(result["confounded_with"], 1.0)
    assert named == pytest.approx(explained)


@pytest.mark.parametrize(("n_replicates", "n_blocks", "confounded"), [(2, 3, []), (3, 4, []), (2, 5, ["ABC"])])
def test_a_replicated_cube_goes_to_blocks_whole(n_replicates: int, n_blocks: int, confounded: list[str]) -> None:
    """The cube blocks of a central composite design are those of a factorial: two replicates in two lost ABC."""
    result = _design(3, "ccd", n_replicates=n_replicates, n_blocks=n_blocks)
    assert result.metadata["blocking"]["confounded_with"] == confounded
    assert result.metadata["blocking"]["orthogonal"]
    runs = _coded(result)
    cube = np.all(np.abs(runs) == 1, axis=1)
    explained = _explained(runs[cube], result.design["Block"].to_numpy()[cube], 3)
    assert [name for name, fraction in explained.items() if fraction > ROUNDING] == confounded


def test_evaluate_design_finds_no_effect_lost_to_blocks_of_whole_replicates() -> None:
    result = _design(3, n_replicates=4, n_blocks=4, n_center_points=0)
    clear = evaluate_design(result, metric="clear_effects")["clear_effects"]
    assert clear["confounded_with_blocks"] == []
    assert sorted(clear["two_factor_interactions"]) == ["A:B", "A:C", "B:C"]
