"""Covering arrays: every combination is held, the run counts against what is known, and the refusals.

The checks here do not use the module's own bookkeeping. Whether an array covers is decided from the
full factorial with ``itertools``, and the smallest binary arrays are confirmed by a search over every
array of that many runs.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from process_improve import experiments
from process_improve.experiments import combination_coverage, covering_array, failing_combinations
from process_improve.experiments import covering_arrays as module

BROWSERS = {
    "browser": ["chrome", "firefox", "safari"],
    "system": ["linux", "mac", "windows"],
    "screen": ["small", "large"],
    "locale": ["en", "de", "fr", "ja"],
}
NOT_TOGETHER = [
    {"browser": "safari", "system": "linux"},
    {"browser": "safari", "system": "windows"},
    {"system": "linux", "locale": "ja", "screen": "small"},
]


@pytest.fixture(autouse=True)
def short_search(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the annealing short, except in the slow tests, which run the whole search."""
    if "slow" not in request.keywords:
        monkeypatch.setattr(module, "_MAX_MOVES", 2000)


def numbered(n_factors: int, n_levels: int) -> dict[str, list[int]]:
    """Return factors with the same number of levels each."""
    return {f"x{index}": list(range(n_levels)) for index in range(n_factors)}


def allowed_runs(levels: dict, disallowed: list[dict] | None = None) -> pd.DataFrame:
    """Return every run of the full factorial that holds no disallowed combination."""
    full = pd.DataFrame(list(itertools.product(*levels.values())), columns=list(levels))
    bad = np.zeros(len(full), dtype=bool)
    for combination in disallowed or []:
        bad |= np.all([full[name] == level for name, level in combination.items()], axis=0)
    return full[~bad]


def combinations_of(frame: pd.DataFrame, strength: int) -> set:
    """Return every combination of ``strength`` factors' levels that a run of the frame holds."""
    return {
        (columns, levels)
        for columns in itertools.combinations(frame.columns, strength)
        for levels in set(map(tuple, frame[list(columns)].itertuples(index=False)))
    }


def assert_covers(design: pd.DataFrame, levels: dict, strength: int, disallowed: list[dict] | None = None) -> None:
    """Fail unless the runs are allowed and hold every combination an allowed run can hold."""
    assert list(design.columns) == list(levels)
    if disallowed is None:
        # Every combination is wanted, so the full factorial, which can be large, is not written out.
        for name, column in levels.items():
            assert set(design[name]) <= set(column)
        wanted = {
            (columns, held)
            for columns in itertools.combinations(levels, strength)
            for held in itertools.product(*(levels[name] for name in columns))
        }
    else:
        allowed = allowed_runs(levels, disallowed)
        assert set(map(tuple, design.itertuples(index=False))) <= set(map(tuple, allowed.itertuples(index=False)))
        wanted = combinations_of(allowed, strength)
    assert wanted <= combinations_of(design, strength)


# --------------------------------------------------------------------------- the array covers


@pytest.mark.parametrize(
    ("levels", "strength"),
    [
        (numbered(2, 2), 1),
        (numbered(2, 2), 2),
        (numbered(7, 2), 2),
        (numbered(6, 3), 2),
        (numbered(4, 6), 2),
        (numbered(5, 2), 3),
        (numbered(4, 3), 3),
        (numbered(5, 2), 4),
        (numbered(5, 2), 5),
        ({"a": [0, 1, 2], "b": [0, 1, 2], "c": [0, 1], "d": [0, 1], "e": [0, 1]}, 2),
        ({"a": list(range(5)), "b": [0, 1], "c": [0, 1, 2], "d": [0, 1]}, 3),
        (BROWSERS, 2),
        (BROWSERS, 3),
        (BROWSERS, 4),
    ],
)
def test_every_combination_is_in_a_run(levels: dict, strength: int) -> None:
    """Every combination of ``strength`` factors' levels is held, by the full factorial's own count."""
    result = covering_array(levels, strength, random_state=3)
    assert_covers(result["design"], levels, strength)
    assert result["lower_bound"] <= len(result["design"])
    assert isinstance(result["lower_bound"], int)
    assert combination_coverage(result["design"], strength, levels) == 1.0


@pytest.mark.parametrize("strength", [1, 2, 3, 4])
def test_disallowed_combinations_are_in_no_run(strength: int) -> None:
    """With disallowed combinations, the runs are allowed and hold all that an allowed run can."""
    result = covering_array(BROWSERS, strength, NOT_TOGETHER, random_state=1)
    assert_covers(result["design"], BROWSERS, strength, NOT_TOGETHER)
    assert result["lower_bound"] <= len(result["design"])
    assert combination_coverage(result["design"], strength, BROWSERS, NOT_TOGETHER) == 1.0


def test_a_combination_that_no_allowed_run_holds_is_not_asked_for() -> None:
    """A level that every run would need a disallowed combination for is in no run, and is not missed."""
    levels = {"a": [0, 1, 2], "b": [0, 1], "c": [0, 1]}
    no_first_level = [{"a": 0, "b": 0}, {"a": 0, "b": 1}]
    result = covering_array(levels, 2, no_first_level, random_state=0)
    assert_covers(result["design"], levels, 2, no_first_level)
    assert 0 not in set(result["design"]["a"])
    assert (len(result["design"]), result["lower_bound"]) == (4, 4)
    assert combination_coverage(result["design"], 2, levels, no_first_level) == 1.0
    # Without the disallowed combinations, the same runs miss the pairs of the first level.
    assert combination_coverage(result["design"], 2, levels) == pytest.approx(12 / 16)


def test_a_disallowed_level_and_a_disallowed_combination_of_more_factors() -> None:
    """A disallowed combination may have fewer factors than ``strength``, or more."""
    levels = numbered(4, 3)
    disallowed = [{"x0": 2}, {"x1": 0, "x2": 0, "x3": 0}]
    result = covering_array(levels, 2, disallowed, random_state=0)
    assert_covers(result["design"], levels, 2, disallowed)
    assert 2 not in set(result["design"]["x0"])


def test_the_search_keeps_to_the_allowed_runs() -> None:
    """The annealing passes over a change that would write a disallowed combination into a run."""
    levels = numbered(6, 3)
    disallowed = [{"x0": 0, "x1": 0}, {"x2": 1, "x3": 1}, {"x4": 2, "x5": 2}, {"x0": 1, "x5": 1}]
    result = covering_array(levels, 2, disallowed, random_state=5)
    assert_covers(result["design"], levels, 2, disallowed)


NOT_TOGETHER_RULES = [
    "browser == 'safari' and system != 'mac'",
    "system == 'linux' and locale == 'ja' and screen == 'small'",
]


def test_rules_disallow_the_combinations_they_hold_for() -> None:
    """The rules that say what NOT_TOGETHER lists give its combinations, and so the same array (#1553)."""
    as_rules = covering_array(BROWSERS, disallowed=NOT_TOGETHER_RULES, random_state=1)
    as_combinations = covering_array(BROWSERS, disallowed=NOT_TOGETHER, random_state=1)
    pd.testing.assert_frame_equal(as_rules["design"], as_combinations["design"])
    assert_covers(as_rules["design"], BROWSERS, 2, NOT_TOGETHER)
    mixed = [NOT_TOGETHER_RULES[0], NOT_TOGETHER[2]]
    assert combination_coverage(as_rules["design"], 2, BROWSERS, mixed) == 1.0


@pytest.mark.parametrize(
    ("rule", "holds"),
    [
        ("x0 + x1 > 3", lambda run: run.x0 + run.x1 > 3),
        ("x0 == 1 or x1 == 2", lambda run: run.x0 == 1 or run.x1 == 2),
        ("not (x0 < 2 and x2 != 0)", lambda run: not (run.x0 < 2 and run.x2 != 0)),
        ("x0 * x1 >= x2 + 2 and x3 != 1", lambda run: run.x0 * run.x1 >= run.x2 + 2 and run.x3 != 1),
    ],
)
def test_a_rule_disallows_where_it_holds_with_the_fewest_factors(rule: str, holds: object) -> None:
    """A run of the full factorial holds a combination of the rule's exactly where the rule holds.

    No factor of a combination can be left out without taking in a run where the rule does not hold.
    """
    levels = numbered(4, 3)
    full = pd.DataFrame(list(itertools.product(*levels.values())), columns=list(levels))
    expected = full.apply(holds, axis=1).to_numpy()
    combinations = module._coded([rule], list(levels), list(levels.values()))
    runs = full.to_numpy()
    held = np.zeros(len(full), bool)
    for factors, levels_held in combinations:
        held |= (runs[:, factors] == levels_held).all(axis=1)
        for left_out in range(len(factors)):
            kept = np.delete(np.arange(len(factors)), left_out)
            wider = (runs[:, factors[kept]] == levels_held[kept]).all(axis=1)
            assert not expected[wider].all()
    np.testing.assert_array_equal(held, expected)
    if rule == "x0 == 1 or x1 == 2":
        assert [(f.tolist(), h.tolist()) for f, h in combinations] == [([0], [1]), ([1], [2])]


def test_a_rule_names_a_factor_in_back_ticks() -> None:
    levels = {"cpu cores": [1, 2, 4, 8], "system": ["linux", "mac"], "disk": ["ssd", "hdd"]}
    result = covering_array(levels, disallowed=["`cpu cores` > 2 and system == 'mac'"], random_state=0)
    assert_covers(result["design"], levels, 2, [{"cpu cores": 4, "system": "mac"}, {"cpu cores": 8, "system": "mac"}])


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        ("x0 > 'a'", "The disallowed rule \"x0 > 'a'\" cannot be worked out on the levels"),
        ("x0 + 1", "joins a part that is not a comparison"),
        ("x0 == 1 and x1", "joins a part that is not a comparison"),
        ("x0 > 20", "holds for no combination of the levels of x0. Check the levels it names"),
        ("x0 == 1 or x1 == 'x'", r"compares 'x1' with 'x', which is not one of its levels \[0, 1, 2"),
        ("10 != x0 and x1 == 2", "compares 'x0' with 10"),
        ("x0 ** 2 > 3", r"raises to a power \(\*\*\), which a rule cannot"),
        ("x0 == 1 / 0", "cannot be worked out on the levels: division by zero"),
        ("x0 * 100000000000000000000000 > 5", "cannot be worked out on the levels"),
        ("class == 1", "cannot be read: .* goes in back-ticks"),
        ("x0 >= 0 or x1 >= 0", "holds for every combination of the levels of x0, x1"),
        ("x9 == 0", "names 'x9', which is not a factor"),
        ("1 > 0", "names no factor"),
        ("__import__('os')", "cannot be read: .* A rule compares factors with their levels"),
        ("x0 ==", "cannot be read"),
        ("x0 + x1 + x2 + x3 + x4 > 5", "100,000 combinations of levels, more than the 10,000"),
    ],
)
def test_rules_that_are_refused(rule: str, message: str) -> None:
    """A rule that cannot be read, cannot be checked, or disallows nothing or everything is refused, with why."""
    with pytest.raises(ValueError, match=message):
        covering_array(numbered(5, 10), disallowed=[rule])


def test_a_rule_whose_integer_arithmetic_wraps_is_refused() -> None:
    """3037000500 squared is past 2**63: in 64 bits it wraps to a negative number, and would disallow the pair."""
    levels = {"a": [3037000500, 1], "b": [3037000500, 1], "c": [0, 1]}
    with pytest.raises(ValueError, match="goes past what 64-bit numbers hold"):
        covering_array(levels, disallowed=["a * b < 0"], random_state=0)
    # Each step is checked, so a bitwise | after the product does not hide it.
    with pytest.raises(ValueError, match="'a \\* b' goes past what 64-bit numbers hold"):
        covering_array(levels, disallowed=["((a * b) | c) < 0"], random_state=0)
    # Within 64 bits the rule is worked as before: only the pair of the two large levels is disallowed.
    result = covering_array(levels, disallowed=["a + b > 6000000000"], random_state=0)
    assert_covers(result["design"], levels, 2, [{"a": 3037000500, "b": 3037000500}])
    # A sum past 2**63 by one, which floats would round back onto the level, is caught too.
    with pytest.raises(ValueError, match="goes past what 64-bit numbers hold"):
        covering_array({"a": [2**63 - 1, 1], "b": [0, 1], "c": [0, 1]}, disallowed=["a + b > a"], random_state=0)
    # Levels past 2**53, which floats round, are compared exactly and are not refused.
    big = {"a": [2**53, 2**53 + 1], "b": [2**53 + 1, 2**53], "c": [0, 1]}
    result = covering_array(big, disallowed=["a > b"], random_state=0)
    assert_covers(result["design"], big, 2, [{"a": 2**53 + 1, "b": 2**53}])
    # A narrower integer type is worked in 64 bits, as Python integers are: 50000 squared fits.
    narrow = {"a": [np.int32(50000), np.int32(1)], "b": [np.int32(50000), np.int32(1)], "c": [0, 1]}
    result = covering_array(narrow, disallowed=["a * b > 2147483648"], random_state=0)
    assert_covers(result["design"], narrow, 2, [{"a": 50000, "b": 50000}])
    # Unsigned levels that 64 bits hold are worked as signed: 5 - 10 is below zero, not a wrapped large number.
    unsigned = {"a": [np.uint64(5), np.uint64(20)], "b": [0, 1], "c": [0, 1]}
    result = covering_array(unsigned, disallowed=["a - 10 < b"], random_state=0)
    assert_covers(result["design"], unsigned, 2, [{"a": 5}])
    # A level past 2**63 with a signed level: numpy works them in floats, which round past 2**53.
    with pytest.raises(ValueError, match="works signed and unsigned 64-bit numbers together"):
        covering_array(
            {"a": [2**63 + 1, 2**63 + 8192, 1], "b": [0, 1], "c": [0, 1]},
            disallowed=["a - b > 9223372036854775808"],
            random_state=0,
        )


@pytest.mark.parametrize(
    ("rule", "disallowed"),
    [
        # | and ~ on integers are bitwise, which cannot wrap, and are not checked
        ("(a | b) > 5", [{"a": 10}, {"a": 100}]),
        ("~a < -50", [{"a": 100}]),
        ("(4 | a) > 5", [{"a": 10}, {"a": 100}]),  # the constant first, so it is the side read
        ("((a + 1) | b) > 50", [{"a": 100}]),
        ("(-a | b) < -50", [{"a": 100}]),
        ("(abs(a) | b) > 50", [{"a": 100}]),
        # | between conditions is "or"
        ("(a > 50) | (b == 3)", [{"a": 100}, {"b": 3}]),
        # log and / give decimals, which do not wrap
        ("log(a) > 3", [{"a": 100}]),
        # a division by 0 is infinite, not an error
        ("(a - 1) / (b - 1) > 50", [{"a": 100, "b": 1}, {"a": 10, "b": 1}, {"a": 100, "b": 2}]),
    ],
)
def test_a_rule_that_does_not_wrap_is_not_refused(rule: str, disallowed: list[dict]) -> None:
    levels = {"a": [1, 10, 100], "b": [1, 2, 3], "c": [0, 1]}
    result = covering_array(levels, disallowed=[rule], random_state=0)
    assert_covers(result["design"], levels, 2, disallowed)


def test_a_factor_with_levels_true_and_false_stands_alone_in_a_rule() -> None:
    """True is not the level 1, in a rule as in a mapping."""
    levels = {"flag": [True, False], "b": ["x", "y"], "c": [1, 2]}
    result = covering_array(levels, disallowed=["not flag and b == 'x'"], random_state=0)
    assert_covers(result["design"], levels, 2, [{"flag": False, "b": "x"}])
    with pytest.raises(ValueError, match="compares 'flag' with 1, which is not one of its levels"):
        covering_array(levels, disallowed=["flag == 1"])


def test_the_levels_are_the_callers_own() -> None:
    """The design holds the levels as they were given, and the same seed gives the same design."""
    first = covering_array(BROWSERS, 2, random_state=11)["design"]
    again = covering_array(BROWSERS, 2, random_state=11)["design"]
    pd.testing.assert_frame_equal(first, again)
    from_generator = covering_array(BROWSERS, 2, random_state=np.random.default_rng(11))["design"]
    pd.testing.assert_frame_equal(first, from_generator)
    for name, column in BROWSERS.items():
        assert set(first[name]) == set(column)
    assert list(first.index) == list(range(len(first)))


# --------------------------------------------------------------------------- run counts that are known


@pytest.mark.parametrize("disallowed", [None, NOT_TOGETHER])
def test_runs_already_made_are_kept_first_and_the_rest_is_added(disallowed: list[dict] | None) -> None:
    """The array keeps the runs made, first and in their order, and covers what they do not hold."""
    made = allowed_runs(BROWSERS, NOT_TOGETHER).sample(5, random_state=1)
    result = covering_array(BROWSERS, disallowed=disallowed, existing_runs=made, random_state=0)
    design = result["design"]
    assert_covers(design, BROWSERS, 2, disallowed)
    pd.testing.assert_frame_equal(design.iloc[:5], made.reset_index(drop=True))
    # The added runs hold at least one run of each combination of the set with the most combinations not yet held.
    largest = max(
        len(set(itertools.product(*(BROWSERS[name] for name in columns))) - set(map(tuple, made[list(columns)].values)))
        for columns in itertools.combinations(BROWSERS, 2)
    )
    assert result["lower_bound"] >= 5 + largest
    assert len(design) >= result["lower_bound"]


@pytest.mark.parametrize("disallowed", [None, [{"a": 0, "b": 0}]])
def test_runs_that_already_cover_are_the_whole_array(disallowed: list[dict] | None) -> None:
    """Nothing is added when the runs made hold every combination that can be run."""
    levels = {"a": [0, 1], "b": [0, 1]}
    made = allowed_runs(levels, disallowed).iloc[::-1]
    result = covering_array(levels, disallowed=disallowed, existing_runs=made, random_state=0)
    pd.testing.assert_frame_equal(result["design"], made.reset_index(drop=True))
    assert result["lower_bound"] == len(made)


def test_no_runs_made_gives_the_array_without_them() -> None:
    """An empty frame of runs made changes nothing."""
    empty = pd.DataFrame({name: [] for name in BROWSERS})
    seeded = covering_array(BROWSERS, existing_runs=empty, random_state=3)
    pd.testing.assert_frame_equal(seeded["design"], covering_array(BROWSERS, random_state=3)["design"])


# --------------------------------------------------------------------------- each combination in `times` runs


def fewest_runs_holding(design: pd.DataFrame, levels: dict, strength: int, disallowed: list[dict] | None) -> int:
    """Return the fewest runs of the design that hold any combination an allowed run can hold."""
    wanted = combinations_of(allowed_runs(levels, disallowed), strength)
    return min(
        int((design[list(columns)] == pd.Series(held, index=list(columns))).all(axis=1).sum())
        for columns, held in wanted
    )


@pytest.mark.parametrize(
    ("levels", "strength", "times", "disallowed"),
    [
        (numbered(5, 2), 2, 2, None),
        (numbered(4, 3), 2, 3, None),
        (numbered(5, 2), 3, 2, None),
        ({"a": [0, 1, 2], "b": [0, 1], "c": [0, 1, 2, 3], "d": [0, 1]}, 2, 2, None),
        (BROWSERS, 2, 2, NOT_TOGETHER),
        (BROWSERS, 2, 3, None),
    ],
)
def test_each_combination_is_in_times_runs(levels: dict, strength: int, times: int, disallowed: list | None) -> None:
    """Every combination an allowed run can hold is in at least ``times`` runs, by a count over the full factorial."""
    result = covering_array(levels, strength, disallowed=disallowed, times=times, random_state=3)
    design = result["design"]
    assert_covers(design, levels, strength, disallowed)
    assert fewest_runs_holding(design, levels, strength, disallowed) >= times
    assert result["lower_bound"] <= len(design)
    assert combination_coverage(design, strength, levels, disallowed=disallowed, times=times) == 1.0


def test_the_lower_bound_is_each_combination_times_over() -> None:
    """Four two-level factors take Katona's 5 runs once; twice, the bound is 2 x 4 combinations, not 2 x 5 runs."""
    result = covering_array(numbered(4, 2), 2, times=2, random_state=0)
    assert result["lower_bound"] == 8
    assert len(result["design"]) >= 8
    assert fewest_runs_holding(result["design"], numbered(4, 2), 2, None) >= 2


def test_bushs_array_repeated_is_the_smallest_array_of_index_two() -> None:
    """Three three-level factors take Bush's nine runs twice: 18, which is the bound."""
    result = covering_array(numbered(3, 3), 2, times=2, random_state=0)
    assert len(result["design"]) == result["lower_bound"] == 18


@pytest.mark.parametrize(("times", "n_added"), [(2, 0), (3, 4)])
def test_runs_made_count_toward_times(times: int, n_added: int) -> None:
    """The full factorial of three two-level factors holds each pair twice, so only a third time needs runs."""
    made = allowed_runs(numbered(3, 2))
    result = covering_array(numbered(3, 2), times=times, existing_runs=made, random_state=0)
    design = result["design"]
    pd.testing.assert_frame_equal(design.iloc[:8], made.reset_index(drop=True))
    assert result["lower_bound"] == 8 + n_added
    assert fewest_runs_holding(design, numbered(3, 2), 2, None) >= times


def test_runs_made_once_need_one_run_more_each() -> None:
    """Four runs that hold each pair once need four runs more for each pair to be held twice."""
    made = pd.DataFrame({"x0": [0, 0, 1, 1], "x1": [0, 1, 0, 1], "x2": [0, 1, 1, 0]})
    result = covering_array(numbered(3, 2), times=2, existing_runs=made, random_state=0)
    assert result["lower_bound"] == len(result["design"]) == 8
    assert fewest_runs_holding(result["design"], numbered(3, 2), 2, None) == 2


def test_coverage_counts_a_combination_held_times_over() -> None:
    """A combination counts only when at least ``times`` runs hold it."""
    full = allowed_runs(numbered(3, 2))
    half = pd.DataFrame({"x0": [0, 0, 1, 1], "x1": [0, 1, 0, 1], "x2": [0, 1, 1, 0]})
    assert combination_coverage(full, times=2) == 1.0
    assert combination_coverage(full, times=3) == 0.0
    assert combination_coverage(half, times=1) == 1.0
    assert combination_coverage(pd.concat([half, half.iloc[:2]]), times=2) == 0.5


def most_factors(n_runs: int) -> int:
    """Return the most two-level factors that an array of ``n_runs`` runs holds every pair of levels of.

    Every column of the array is tried. A column and its complement serve alike, so the first run is
    set to the first level. The search adds one column at a time and keeps those that show all four
    pairs with each column taken before.
    """
    columns = [np.array(bits) for bits in itertools.product([0, 1], repeat=n_runs) if bits[0] == 0]
    shows_all = np.array([[len(set(zip(a.tolist(), b.tolist(), strict=True))) == 4 for b in columns] for a in columns])

    def largest(chosen: list[int], candidates: list[int]) -> int:
        best = len(chosen)
        for position, column in enumerate(candidates):
            rest = [other for other in candidates[position + 1 :] if shows_all[column, other]]
            if len(chosen) + 1 + len(rest) > best:
                best = max(best, largest([*chosen, column], rest))
        return best

    return largest([], list(range(len(columns))))


@pytest.mark.parametrize(("n_runs", "n_factors"), [(4, 3), (5, 4), (6, 10)])
def test_the_most_two_level_factors_for_a_run_count(n_runs: int, n_factors: int) -> None:
    """A search over every array confirms the most factors that 4, 5 and 6 runs hold all pairs of."""
    assert most_factors(n_runs) == n_factors


@pytest.mark.parametrize(
    ("n_factors", "n_runs"),
    [(2, 4), (3, 4), (4, 5), (5, 6), (10, 6), (11, 7), (15, 7), (16, 8), (35, 8), (36, 9), (56, 9), (57, 10)],
)
def test_two_level_pairs_take_the_fewest_runs(n_factors: int, n_runs: int) -> None:
    """For two-level factors and strength 2, the run count is the smallest there is."""
    levels = {f"x{index}": ["off", "on"] for index in range(n_factors)}
    result = covering_array(levels, 2, random_state=0)
    assert (len(result["design"]), result["lower_bound"]) == (n_runs, n_runs)
    codes = result["design"].eq("on").to_numpy().astype(int)
    for a, b in itertools.combinations(range(n_factors), 2):
        assert len(set(zip(codes[:, a].tolist(), codes[:, b].tolist(), strict=True))) == 4


@pytest.mark.parametrize(
    ("order", "strength"), [(2, 2), (2, 3), (3, 2), (3, 3), (3, 4), (4, 2), (4, 3), (5, 2), (7, 2), (8, 2), (9, 2)]
)
def test_the_orthogonal_array_shows_each_combination_once(order: int, strength: int) -> None:
    """Bush's array has ``order + 1`` factors, and every ``strength`` of them show each combination once."""
    array = module._bush(np.full(order + 1, order), strength)
    assert array is not None
    assert array.shape == (order**strength, order + 1)
    for columns in itertools.combinations(range(order + 1), strength):
        held = set(map(tuple, array[:, columns].tolist()))
        assert len(held) == order**strength


@pytest.mark.parametrize(
    ("levels", "strength", "n_runs"),
    [
        (numbered(4, 3), 2, 9),
        (numbered(5, 4), 2, 16),
        (numbered(6, 5), 2, 25),
        (numbered(9, 8), 2, 64),
        (numbered(4, 3), 3, 27),
        (numbered(5, 4), 3, 64),
        (numbered(3, 2), 3, 8),
        ({"a": [0, 1, 2], "b": [0, 1, 2], "c": [0, 1], "d": [0, 1], "e": [0, 1]}, 2, 9),
        ({"a": list(range(5)), "b": list(range(5)), "c": [0, 1, 2], "d": [0, 1], "e": [0, 1, 2, 3]}, 2, 25),
    ],
)
def test_a_prime_power_of_levels_takes_the_fewest_runs(levels: dict, strength: int, n_runs: int) -> None:
    """With at most ``q + 1`` factors of at most ``q`` levels, the run count is the lower bound."""
    result = covering_array(levels, strength, random_state=0)
    assert_covers(result["design"], levels, strength)
    assert (len(result["design"]), result["lower_bound"]) == (n_runs, n_runs)


def test_the_orthogonal_array_is_not_built_when_it_does_not_fit() -> None:
    """Bush's array holds at most ``q + 1`` factors, and is not built with more than 20,000 runs."""
    assert module._bush(np.full(5, 3), 2) is None
    assert module._bush(np.full(6, 5), 2) is not None
    assert module._bush(np.full(4, 29), 3) is None
    # Six levels are folded from the array of seven.
    assert module._bush(np.full(4, 6), 2).shape == (49, 4)
    assert module._two_level_pairs(np.full(4, 2), 3) is None
    assert module._two_level_pairs(np.array([2, 2, 3]), 2) is None


@pytest.mark.slow
@pytest.mark.parametrize(
    ("levels", "strength", "reached"),
    [
        (numbered(5, 3), 2, 11),
        (numbered(8, 3), 2, 13),
        (numbered(8, 2), 3, 12),
        (numbered(5, 3), 3, 33),
    ],
)
def test_the_whole_search_keeps_its_run_counts(levels: dict, strength: int, reached: int) -> None:
    """Where no construction applies, the whole search gives the run count it gave when it was written.

    One run more is let through, since the count depends on the random numbers. The counts are above
    the lower bound, and were not compared with the published tables of the smallest arrays known.
    """
    result = covering_array(levels, strength, random_state=0)
    assert_covers(result["design"], levels, strength)
    assert result["lower_bound"] < len(result["design"]) <= reached + 1


def test_the_search_removes_runs_from_the_greedy_array() -> None:
    """The reduction gives fewer runs than the array it starts from, and stops when it finds no fewer."""
    levels = numbered(8, 3)
    coverage = module._Coverage.of(np.full(8, 3), 2, [])
    greedy = module._greedy(coverage, np.random.default_rng(0))
    reduced = module._reduced(coverage, greedy, coverage.lower_bound(), np.random.default_rng(0))
    assert coverage.lower_bound() < len(reduced) < len(greedy)
    assert_covers(pd.DataFrame(reduced, columns=list(levels)), levels, 2)
    # No search of this length takes the nine-run bound: the smallest array has more runs.
    assert module._one_run_fewer(coverage, reduced[:10].copy(), np.random.default_rng(0), 30_000) == (None, 30_000)


def test_the_moves_of_all_run_counts_together_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """The total budget bounds the time: with none left, the search returns the array it was given."""
    coverage = module._Coverage.of(np.full(8, 3), 2, [])
    greedy = module._greedy(coverage, np.random.default_rng(0))
    monkeypatch.setattr(module, "_MAX_TOTAL_MOVES", 0)
    np.testing.assert_array_equal(module._reduced(coverage, greedy, 9, np.random.default_rng(0)), greedy)


# --------------------------------------------------------------------------- the pieces


def test_a_combinations_place_and_its_levels_agree() -> None:
    """Each combination has one place, and the place gives the combination back."""
    coverage = module._Coverage.of(np.array([3, 2, 4, 2]), 3, [])
    runs = np.array(list(itertools.product(range(3), range(2), range(4), range(2))))
    places = coverage.indices(runs)
    assert sorted(set(places.ravel().tolist())) == list(range(len(coverage.required)))
    for run, row in zip(runs[::7], places[::7], strict=True):
        for place in row:
            assert all(run[factor] == level for factor, level in coverage.combination(int(place)).items())
    assert (coverage.counts(runs) == np.repeat([48 // 24, 48 // 12, 48 // 24, 48 // 16], [24, 12, 24, 16])).all()
    assert coverage.lower_bound() == 24
    assert coverage.sets_sharing(0).tolist() == [0, 1, 2, 3]
    pairs = module._Coverage.of(np.full(5, 2), 2, [])
    # The pair of the last two factors shares a factor with every pair but the three of the first three factors.
    assert len(pairs.sets_sharing(len(pairs.required) - 1)) == 7
    assert pairs.sets_sharing(len(pairs.required) - 1) is pairs.sets_sharing(len(pairs.required) - 2)


def test_a_run_is_completed_only_when_an_allowed_run_exists() -> None:
    """The completion goes back over its choices, and gives None when every completion is disallowed."""
    rng = np.random.default_rng(0)
    names, values = ["a", "b", "c"], [[0, 1], [0, 1], [0, 1]]
    # With a at 0, b must be 1 and then c must be 0, so one run is left.
    one_left = module._coded([{"a": 0, "b": 0}, {"b": 1, "c": 1}, {"a": 0, "c": 1}], names, values)
    coverage = module._Coverage.of(np.full(3, 2), 2, one_left)
    for _ in range(10):
        assert coverage.completed({0: 0}, rng).tolist() == [0, 1, 0]
    assert coverage.completed({0: 0, 1: 0}, rng) is None
    none_left = module._coded([{"a": 0, "b": 0}, {"a": 0, "b": 1}], names, values)
    coverage = module._Coverage.of(np.full(3, 2), 2, none_left)
    assert not coverage.allowed(np.array([0, 1, -1]))
    assert coverage.allowed(np.array([0, -1, -1]))
    for _ in range(10):
        assert coverage.completed({0: 0}, rng) is None
    # The search showed that no run holds a at 0, so a at 0 alone is now disallowed.
    assert not coverage.allowed(np.array([0, -1, -1]))


def test_a_level_that_no_run_can_hold_does_not_send_the_search_through_every_factor() -> None:
    """x0 at 0 is impossible only through x1, so the factors of a disallowed combination go first (#1553).

    The search went back through every factor before x1, three times longer for each: minutes at 16 factors.
    """
    levels = numbered(14, 3)
    disallowed = [{"x0": 0, "x1": level} for level in range(3)]
    result = covering_array(levels, disallowed=disallowed, random_state=0)
    assert_covers(result["design"], levels, 2, disallowed)
    assert not (result["design"]["x0"] == 0).any()


def test_a_combination_that_no_run_holds_is_kept_as_disallowed() -> None:
    """Once the search shows that no allowed run holds a combination, the next search skips it at once."""
    names, values = ["a", "b", "c"], [[0, 1], [0, 1], [0, 1]]
    coverage = module._Coverage.of(np.full(3, 2), 2, module._coded([{"a": 0, "b": 0}, {"a": 0, "b": 1}], names, values))
    assert coverage.completed({0: 0, 2: 1}, np.random.default_rng(0)) is None
    assert [(factors.tolist(), held.tolist()) for factors, held in coverage.disallowed[2:]] == [([0, 2], [0, 1])]


def test_a_search_that_tries_too_many_levels_stops_with_a_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disallowed pairs can pose a colouring of four factors, all linked, with three colours: there is none."""
    names = [f"x{index}" for index in range(4)]
    clashes = [{a: colour, b: colour} for a, b in itertools.combinations(names, 2) for colour in range(3)]
    coverage = module._Coverage.of(np.full(4, 3), 2, module._coded(clashes, names, [[0, 1, 2]] * 4))
    monkeypatch.setattr(module, "_MAX_SEARCH_TRIES", 5)
    with pytest.raises(ValueError, match=r"tried more than 5 levels\. The disallowed combinations are too entangled"):
        coverage.completed({}, np.random.default_rng(0))


# --------------------------------------------------------------------------- coverage of a set of runs


def test_coverage_of_arrays_that_are_known() -> None:
    """The fraction held is what the definition gives for arrays that can be counted by hand."""
    half = pd.DataFrame({"a": [0, 0, 1, 1], "b": [0, 1, 0, 1], "c": [0, 1, 1, 0]})
    assert combination_coverage(half, 1) == 1.0
    assert combination_coverage(half, 2) == 1.0
    assert combination_coverage(half, 3) == pytest.approx(4 / 8)
    nine = pd.DataFrame(module._bush(np.full(4, 3), 2), columns=list("abcd"))
    assert combination_coverage(nine, 2) == 1.0
    assert combination_coverage(nine, 3) == pytest.approx(9 / 27)
    assert combination_coverage(nine, 4) == pytest.approx(9 / 81)
    one_run = nine.iloc[[0]]
    assert combination_coverage(one_run, 2) == 1.0
    assert combination_coverage(one_run, 2, {name: [0, 1, 2] for name in "abcd"}) == pytest.approx(6 / 54)


@pytest.mark.parametrize("seed", range(5))
def test_coverage_agrees_with_a_count_over_the_full_factorial(seed: int) -> None:
    """For random runs, with and without disallowed combinations, the fraction is the direct count."""
    rng = np.random.default_rng(seed)
    allowed = allowed_runs(BROWSERS, NOT_TOGETHER)
    runs = allowed.sample(6, random_state=seed).reset_index(drop=True)
    strength = int(rng.integers(1, 5))
    direct = len(combinations_of(runs, strength)) / len(combinations_of(allowed, strength))
    assert combination_coverage(runs, strength, BROWSERS, NOT_TOGETHER) == pytest.approx(direct)
    every = allowed_runs(BROWSERS)
    direct = len(combinations_of(runs, strength)) / len(combinations_of(every, strength))
    assert combination_coverage(runs, strength, BROWSERS) == pytest.approx(direct)


@pytest.mark.parametrize(
    "disallowed",
    [
        [{"b": 2}],
        ["b == 2"],
        [{"a": a, "b": 2, "c": c} for a in (0, 1) for c in (0, 1)],
    ],
    ids=["one factor", "a rule", "three factors"],
)
def test_a_disallowed_run_does_not_count_what_no_allowed_run_can_hold(disallowed: list) -> None:
    """The run (0, 2, 1) cannot be made; its pairs with b = 2 are not counted, however the cells are written (#1553).

    With b below 2, an allowed run can hold 12 combinations of two levels, 4 for each pair of factors. The runs
    (0, 0, 0) and (1, 1, 1) hold 6 of them, and the disallowed run adds (a, c) = (0, 1): 7 of 12.
    """
    levels = {"a": [0, 1], "b": [0, 1, 2], "c": [0, 1]}
    runs = pd.DataFrame({"a": [0, 1, 0], "b": [0, 1, 2], "c": [0, 1, 1]})
    assert combination_coverage(runs, 2, levels, disallowed) == pytest.approx(7 / 12)


def test_coverage_takes_columns_that_are_not_text_and_levels_in_any_order() -> None:
    """Column names of any type serve, and ``levels`` may name the factors in another order."""
    runs = pd.DataFrame({0: [0, 0, 1, 1], 1: ["u", "v", "u", "v"]})
    assert combination_coverage(runs, 2) == 1.0
    assert combination_coverage(runs, 2, {"1": ["u", "v", "w"], "0": [0, 1]}) == pytest.approx(4 / 6)


# --------------------------------------------------------------------------- the combinations that fail


@pytest.mark.parametrize("seed", range(6))
def test_the_cause_of_the_failures_is_a_candidate(seed: int) -> None:
    """When one combination makes a run fail, it is listed, with the number of runs that hold it."""
    rng = np.random.default_rng(seed)
    levels = numbered(6, 3)
    design = covering_array(levels, 2, random_state=seed)["design"]
    first, second = rng.choice(6, size=2, replace=False).tolist()
    cause = {f"x{first}": int(rng.integers(3)), f"x{second}": int(rng.integers(3))}
    fails = np.all([design[name] == level for name, level in cause.items()], axis=0)
    assert fails.any()
    found = failing_combinations(design, ~fails, strength=2)
    assert list(found.columns) == ["combination", "n_factors", "n_failing_runs"]
    assert found[found["combination"] == cause]["n_failing_runs"].tolist() == [int(fails.sum())]
    # Every candidate is in a failing run and in no passing run, and none contains another.
    for held in found["combination"]:
        holds = np.all([design[name] == level for name, level in held.items()], axis=0)
        assert holds.any()
        assert not (holds & ~fails).any()
    for one, other in itertools.permutations(found["combination"], 2):
        assert not one.items() < other.items()
    assert found["n_factors"].is_monotonic_increasing
    assert found["n_factors"].tolist() == [len(held) for held in found["combination"]]


def test_a_level_that_fails_alone_hides_the_combinations_that_hold_it() -> None:
    """A level that is in failing runs only is listed, and no pair with that level is."""
    design = covering_array(numbered(5, 3), 2, random_state=2)["design"]
    fails = (design["x2"] == 1).to_numpy()
    found = failing_combinations(design, ~fails, strength=3)
    assert found.iloc[0].to_dict() == {"combination": {"x2": 1}, "n_factors": 1, "n_failing_runs": int(fails.sum())}
    assert all("x2" not in held or held == {"x2": 1} for held in found["combination"])
    by_runs = found[found["n_factors"] == 2]["n_failing_runs"]
    assert by_runs.is_monotonic_decreasing


def test_no_failure_gives_no_candidate() -> None:
    """With every run passed the list is empty, and it keeps its columns."""
    design = pd.DataFrame({"a": [0, 0, 1, 1], "b": [0, 1, 0, 1]})
    found = failing_combinations(design, [True] * 4)
    assert found.empty
    assert list(found.columns) == ["combination", "n_factors", "n_failing_runs"]
    assert found["n_failing_runs"].dtype == int
    every = failing_combinations(design, [False] * 4, strength=1)
    assert every["combination"].tolist() == [{"a": 0}, {"a": 1}, {"b": 0}, {"b": 1}]
    assert every["n_failing_runs"].tolist() == [2, 2, 2, 2]


# --------------------------------------------------------------------------- the public names and the refusals


def test_the_names_are_exported() -> None:
    """The three functions are public names of the experiments package."""
    assert {"covering_array", "combination_coverage", "failing_combinations"} <= set(experiments.__all__)
    assert experiments.covering_array is module.covering_array


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"levels": [["a", "b"]]}, "levels is a mapping"),
        ({"levels": {}}, "levels is a mapping"),
        ({"levels": {"a": [0, 1], "b": [0]}}, "The factor 'b' needs a list of at least 2 levels"),
        ({"levels": {"a": [0, 1], "b": [0, 0, 1]}}, "The factor 'b' needs a list of at least 2 levels"),
        ({"levels": {"a": [0, 1], "b": "on"}}, "The factor 'b' needs a list of at least 2 levels"),
        ({"levels": {"a": [0, 1], "b": 3}}, "The factor 'b' needs a list of at least 2 levels"),
        ({"levels": {1: [0, 1], "1": [0, 1]}}, "Every factor needs a different name"),
        (
            {"levels": numbered(3, 2), "strength": 0},
            "strength must be a whole number from 1 to the number of factors, 3",
        ),
        (
            {"levels": numbered(3, 2), "strength": 4},
            "strength must be a whole number from 1 to the number of factors, 3",
        ),
        ({"levels": numbered(3, 2), "strength": 2.0}, "strength must be a whole number"),
        ({"levels": numbered(3, 2), "strength": True}, "strength must be a whole number"),
        ({"levels": numbered(3, 2), "times": 0}, "times must be a whole number from 1 to 10. Got 0"),
        ({"levels": numbered(3, 2), "times": 11}, "times must be a whole number from 1 to 10. Got 11"),
        ({"levels": numbered(3, 2), "times": 2.0}, "times must be a whole number from 1 to 10"),
        ({"levels": numbered(3, 2), "times": True}, "times must be a whole number from 1 to 10"),
        ({"levels": numbered(3, 2), "disallowed": [["x0", 0]]}, "Each disallowed combination is a mapping"),
        ({"levels": numbered(3, 2), "disallowed": [{}]}, "Each disallowed combination is a mapping"),
        ({"levels": numbered(3, 2), "disallowed": [{"x9": 0}]}, "holds 'x9': 0, which is not a level in levels"),
        ({"levels": numbered(3, 2), "disallowed": [{"x0": 2}]}, "holds 'x0': 2, which is not a level in levels"),
        ({"levels": numbered(3, 2), "disallowed": [{"x0": 0}, {"x0": 1}]}, "disallowed leaves no run that is allowed"),
        ({"levels": numbered(2000, 2), "strength": 4}, "more than 2,000,000 combinations of levels"),
        (
            {"levels": {"a": [0, 1]} | numbered(19, 30), "strength": 3},
            "There are 26,470,800 combinations of levels to cover, more than 2,000,000",
        ),
    ],
)
def test_arguments_that_are_refused(arguments: dict, message: str) -> None:
    """Each argument that cannot be used is refused, with what is wrong."""
    with pytest.raises(ValueError, match=message):
        covering_array(**arguments)


@pytest.mark.parametrize(
    ("existing_runs", "message"),
    [
        ([[0, 1, 0]], "existing_runs must be a DataFrame with one column per factor: x0, x1, x2"),
        (pd.DataFrame({"x0": [0], "x1": [1]}), "existing_runs must be a DataFrame with one column per factor"),
        (pd.DataFrame({"x0": [0], "x1": [1], "x2": [2]}), "The factor 'x2' has the level 2 in existing_runs"),
        (pd.DataFrame({"x0": [1, 0], "x1": [1, 0], "x2": [1, 1]}), "Run 1 of existing_runs holds a disallowed"),
    ],
)
def test_runs_made_that_are_refused(existing_runs: object, message: str) -> None:
    """Runs already made are refused when they do not name the factors, or hold what cannot be run."""
    with pytest.raises(ValueError, match=message):
        covering_array(numbered(3, 2), disallowed=[{"x0": 0, "x2": 1}], existing_runs=existing_runs)


@pytest.mark.parametrize("disallowed", [{"x0": 0}, 5, "x0"])
def test_disallowed_that_is_not_a_list(disallowed: object) -> None:
    """Disallowed combinations are given as a list."""
    with pytest.raises((TypeError, ValueError), match="disallowed"):
        covering_array(numbered(3, 2), disallowed=disallowed)
    with pytest.raises((TypeError, ValueError), match="disallowed"):
        combination_coverage(pd.DataFrame(numbered(3, 2)), disallowed=disallowed)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"design": [[0, 1], [1, 0]]}, "design must be a DataFrame with at least one run"),
        ({"design": pd.DataFrame({"a": []})}, "design must be a DataFrame with at least one run"),
        ({"design": pd.DataFrame(numbered(3, 2)), "strength": 4}, "strength must be a whole number from 1 to"),
        ({"design": pd.DataFrame(numbered(3, 2)), "strength": False}, "strength must be a whole number"),
        ({"design": pd.DataFrame(numbered(3, 2)), "times": 0}, "times must be a whole number of at least 1. Got 0"),
        ({"design": pd.DataFrame(numbered(3, 2)), "times": True}, "times must be a whole number of at least 1"),
        (
            {"design": pd.DataFrame(numbered(3, 2)), "levels": numbered(2, 2)},
            "levels must name the columns of design: x0, x1, x2. Got x0, x1",
        ),
        (
            {"design": pd.DataFrame(numbered(3, 2)), "levels": numbered(2, 2) | {"x2": [1, 2]}},
            "The factor 'x2' has the level 0 in design, which is not in levels",
        ),
        ({"design": pd.DataFrame(numbered(3, 2)), "levels": numbered(2, 2) | {"x2": []}}, "at least 1 levels"),
    ],
)
def test_coverage_arguments_that_are_refused(arguments: dict, message: str) -> None:
    """The coverage of runs is refused when the runs or the levels cannot be used."""
    with pytest.raises(ValueError, match=message):
        combination_coverage(**arguments)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"design": [[0, 1]], "passed": [True]}, "design must be a DataFrame with at least one run"),
        ({"design": pd.DataFrame(numbered(3, 2)), "passed": [True]}, "one True or False for each of the 2 runs"),
        ({"design": pd.DataFrame(numbered(3, 2)), "passed": [1, 0]}, "one True or False for each of the 2 runs"),
        ({"design": pd.DataFrame(numbered(3, 2)), "passed": [True, False], "strength": 0}, "strength must be a whole"),
        ({"design": pd.DataFrame(numbered(3, 2)), "passed": [True, False], "strength": 4}, "number of factors, 3"),
    ],
)
def test_failure_arguments_that_are_refused(arguments: dict, message: str) -> None:
    """The failing combinations are refused when the runs or the outcomes cannot be used."""
    with pytest.raises(ValueError, match=message):
        failing_combinations(**arguments)


# A higher strength for some factors: a covering array of variable strength.


def test_a_set_of_factors_takes_a_higher_strength_than_the_others() -> None:
    levels = numbered(8, 3)
    result = covering_array(levels, strength=2, higher_strength=[(["x0", "x1", "x2", "x3"], 3)], random_state=0)
    design = result["design"]
    assert_covers(design, levels, 2)
    assert_covers(design[["x0", "x1", "x2", "x3"]], {name: levels[name] for name in ("x0", "x1", "x2", "x3")}, 3)
    # Its 27 combinations of three factors' levels are the bound, and the search reaches it.
    assert len(design) == result["lower_bound"] == 27
    assert combination_coverage(design, strength=3) < 1.0


def test_sets_that_overlap_each_hold_their_combinations_as_often_as_asked() -> None:
    levels = numbered(6, 2)
    sets = [(["x0", "x1", "x2"], 3), (["x2", "x3", "x4", "x5"], 4)]
    design = covering_array(levels, strength=2, higher_strength=sets, times=2, random_state=1)["design"]
    assert combination_coverage(design, strength=2, times=2) == 1.0
    for factors, higher in sets:
        assert combination_coverage(design[factors], strength=higher, times=2) == 1.0


def test_a_higher_strength_keeps_the_runs_made_and_the_disallowed_combinations() -> None:
    sets = [(["browser", "system", "locale"], 3)]
    result = covering_array(
        BROWSERS, disallowed=NOT_TOGETHER, existing_runs=pd.DataFrame(BROWSER_RUNS[:2]), higher_strength=sets
    )
    design = result["design"]
    assert_covers(design, BROWSERS, 2, NOT_TOGETHER)
    assert design.iloc[:2].to_dict("records") == BROWSER_RUNS[:2]
    names = ["browser", "system", "locale"]
    assert combination_coverage(design[names], strength=3, disallowed=NOT_TOGETHER[:2]) == 1.0


def test_with_every_factor_in_the_set_the_array_has_the_higher_strength() -> None:
    levels = numbered(6, 2)
    result = covering_array(levels, strength=2, higher_strength=[(list(levels), 3)], random_state=0)
    assert_covers(result["design"], levels, 3)
    assert result["lower_bound"] == 8


def test_a_set_of_two_level_factors_at_strength_two_is_bounded_by_its_own_pairs() -> None:
    """The bound of every pair of the 40 factors is not the bound of the pairs of 8 of them."""
    levels = numbered(40, 2)
    eight = [f"x{i}" for i in range(8)]
    result = covering_array(levels, strength=1, higher_strength=[(eight, 2)], random_state=3)
    assert_covers(result["design"][eight], {name: levels[name] for name in eight}, 2)
    assert result["lower_bound"] == 4
    assert len(result["design"]) == 6


@pytest.mark.parametrize(
    ("higher_strength", "error", "message"),
    [
        ({"x0": 3}, TypeError, "must be a list of"),
        ([["x0", "x1", "x2"]], ValueError, "is a pair"),
        ([(["x0", "x9"], 2)], ValueError, "give a list of different factors"),
        ([(["x0", "x0", "x1"], 3)], ValueError, "give a list of different factors"),
        ([("x0x1", 2)], ValueError, "give a list of different factors"),
        ([(["x0", "x1", "x2"], 2)], ValueError, "above strength, 2"),
        ([(["x0", "x1"], 3)], ValueError, "at most its number of factors, 2"),
        ([(["x0", "x1", "x2"], True)], ValueError, "whole number"),
    ],
)
def test_a_higher_strength_that_is_refused(higher_strength: object, error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        covering_array(numbered(4, 2), strength=2, higher_strength=higher_strength)
    with pytest.raises(error, match=message):
        combination_coverage(allowed_runs(numbered(4, 2)), strength=2, higher_strength=higher_strength)
    with pytest.raises(error, match=message):
        failing_combinations(allowed_runs(numbered(4, 2)), [True] * 16, strength=2, higher_strength=higher_strength)


def test_the_coverage_counts_a_set_at_its_higher_strength() -> None:
    """A variable-strength array is checked in one call; the set's combinations are counted beside every pair."""
    levels = numbered(8, 3)
    named = ["x0", "x1", "x2", "x3"]
    sets = [(named, 3)]
    stronger = covering_array(levels, strength=2, higher_strength=sets, random_state=0)["design"]
    assert combination_coverage(stronger, strength=2, higher_strength=sets) == 1.0
    pairs = covering_array(levels, strength=2, random_state=0)["design"]
    assert combination_coverage(pairs, strength=2) == 1.0
    # 252 pairs of the eight factors and 108 triples of the four: an array of pairs misses some of the triples.
    triples = combination_coverage(pairs[named], strength=3)
    assert triples < 1.0
    assert combination_coverage(pairs, strength=2, higher_strength=sets) == pytest.approx((252 + 108 * triples) / 360)


def test_the_coverage_is_the_same_when_counted_one_run_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """The runs are counted in blocks, to bound the memory; a block of one run gives the same coverage."""
    levels = numbered(6, 3)
    design = covering_array(levels, strength=2, random_state=1)["design"]
    sets = [(["x0", "x1", "x2", "x3"], 3)]
    whole = [combination_coverage(design, strength=2, times=times, higher_strength=sets) for times in (1, 2)]
    monkeypatch.setattr(module, "_BLOCK", 1)
    assert [combination_coverage(design, strength=2, times=times, higher_strength=sets) for times in (1, 2)] == whole
    assert 0 < whole[1] < whole[0] < 1


def test_a_set_at_a_higher_strength_lists_the_combinations_of_its_factors() -> None:
    """A set adds its combinations of more factors, and only its own: as at that strength, kept to the set."""
    named = ["x0", "x1", "x2"]
    design = covering_array(numbered(5, 3), strength=2, higher_strength=[(named, 3)], random_state=0)["design"]
    cause = {"x0": 1, "x1": 2, "x2": 0}
    fails = np.all([design[name] == level for name, level in cause.items()], axis=0)
    assert fails.sum() == 1
    found = failing_combinations(design, ~fails, strength=2, higher_strength=[(named, 3)])
    assert cause in found["combination"].tolist()
    assert cause not in failing_combinations(design, ~fails, strength=2)["combination"].tolist()
    every = failing_combinations(design, ~fails, strength=3)
    kept = [len(held) <= 2 or set(held) <= set(named) for held in every["combination"]]
    pd.testing.assert_frame_equal(found, every[kept].reset_index(drop=True))


# The agent tools: covering_array builds the runs, combination_coverage checks them and lists the suspects.

BROWSER_RUNS = allowed_runs(BROWSERS, NOT_TOGETHER).sample(12, random_state=0).to_dict("records")


def test_the_tool_builds_a_covering_array_that_keeps_the_runs_made() -> None:
    from process_improve.tool_spec import execute_tool_call

    tool_input = {"levels": BROWSERS, "disallowed": NOT_TOGETHER, "existing_runs": BROWSER_RUNS[:2]}
    result = execute_tool_call("covering_array", tool_input)
    design = pd.DataFrame(result["design"])
    assert_covers(design, BROWSERS, 2, NOT_TOGETHER)
    assert result["design"][:2] == BROWSER_RUNS[:2]
    assert result["n_runs"] == len(design) >= result["lower_bound"]


def test_the_tools_take_rules() -> None:
    from process_improve.tool_spec import execute_tool_call

    result = execute_tool_call("covering_array", {"levels": BROWSERS, "disallowed": NOT_TOGETHER_RULES})
    assert_covers(pd.DataFrame(result["design"]), BROWSERS, 2, NOT_TOGETHER)
    checked = {"runs": result["design"], "levels": BROWSERS, "disallowed": [NOT_TOGETHER_RULES[0], NOT_TOGETHER[2]]}
    assert execute_tool_call("combination_coverage", checked)["coverage"] == 1.0
    refused = execute_tool_call("covering_array", {"levels": BROWSERS, "disallowed": ["browser == 'opera'"]})
    assert "compares 'browser' with 'opera', which is not one of its levels" in refused["error"]


def test_the_tool_takes_a_higher_strength_and_counts_its_combinations() -> None:
    from process_improve.experiments._tools.covering_array import CoveringArrayInput
    from process_improve.tool_spec import execute_tool_call

    # Each set is an object, not a pair: a tuple schema (prefixItems) is not read by every client.
    assert "prefixItems" not in str(CoveringArrayInput.model_json_schema())

    sets = [{"factors": ["browser", "system", "locale"], "strength": 3}]
    result = execute_tool_call("covering_array", {"levels": BROWSERS, "higher_strength": sets})
    design = pd.DataFrame(result["design"])
    assert_covers(design, BROWSERS, 2)
    assert combination_coverage(design[["browser", "system", "locale"]], strength=3) == 1.0
    assert result["n_runs"] == result["lower_bound"] == 36
    too_many = execute_tool_call(
        "covering_array",
        {"levels": numbered(12, 10), "higher_strength": [{"factors": ["x0", "x1", "x2", "x3"], "strength": 4}]},
    )
    assert too_many["error"].startswith("There are 16,600 combinations of levels to cover")
    too_high = execute_tool_call(
        "covering_array",
        {"levels": numbered(6, 2), "higher_strength": [{"factors": list(numbered(6, 2)), "strength": 5}]},
    )
    assert (
        too_high["error"]
        == "The strength of ['x0', 'x1', 'x2', 'x3', 'x4', 'x5'] must be above 2 and at most 4. Got 5."
    )


def test_the_coverage_tool_takes_a_higher_strength_and_counts_its_combinations() -> None:
    from process_improve.tool_spec import execute_tool_call

    sets = [{"factors": ["browser", "system", "locale"], "strength": 3}]
    design = execute_tool_call("covering_array", {"levels": BROWSERS, "higher_strength": sets})["design"]
    checked = execute_tool_call("combination_coverage", {"runs": design, "higher_strength": sets})
    assert checked["coverage"] == 1.0
    pairs = execute_tool_call("covering_array", {"levels": BROWSERS})["design"]
    assert execute_tool_call("combination_coverage", {"runs": pairs, "higher_strength": sets})["coverage"] < 1.0
    failed = [
        not (run["browser"] == "firefox" and run["system"] == "linux" and run["locale"] == "ja") for run in design
    ]
    listed = execute_tool_call("combination_coverage", {"runs": design, "higher_strength": sets, "passed": failed})
    found = [row["combination"] for row in listed["failing_combinations"]]
    assert {"browser": "firefox", "system": "linux", "locale": "ja"} in found
    # The set's combinations count toward the limit: the 4,800 pairs alone are under it.
    runs = [{"x0": 0, "x1": 0, "x2": 0}]
    too_many = execute_tool_call(
        "combination_coverage",
        {"runs": runs, "levels": numbered(3, 40), "higher_strength": [{"factors": ["x0", "x1", "x2"], "strength": 3}]},
    )
    assert too_many["error"].startswith("There are 68,800 combinations of levels to check")
    too_high = execute_tool_call(
        "combination_coverage", {"runs": runs, "higher_strength": [{"factors": ["x0", "x1"], "strength": 3}]}
    )
    assert too_high["error"] == "The strength of ['x0', 'x1'] must be above 2 and at most 2. Got 3."


@pytest.mark.parametrize("tool", ["covering_array", "combination_coverage"])
def test_a_strength_above_the_factors_is_named_before_any_set(tool: str) -> None:
    """The base strength is the error to fix first: a set's strength must be above it (#1553)."""
    from process_improve.tool_spec import execute_tool_call

    arguments = {"strength": 4, "higher_strength": [{"factors": ["x0", "x1", "x2"], "strength": 3}]}
    if tool == "covering_array":
        arguments["levels"] = numbered(3, 2)
    else:
        arguments["runs"] = [{"x0": 0, "x1": 0, "x2": 0}]
    found = execute_tool_call(tool, arguments)
    assert found["error"] == "strength must be a whole number from 1 to the number of factors, 3. Got 4."


def test_the_tool_counts_a_rule_as_the_combinations_it_holds_for() -> None:
    from process_improve.tool_spec import execute_tool_call

    result = execute_tool_call("covering_array", {"levels": numbered(3, 10), "disallowed": ["x0 + x1 + x2 > 13"]})
    assert result["error"].startswith("The disallowed entries hold 218 combinations of levels; the tool takes at most")


def test_the_tool_refuses_more_combinations_than_it_covers() -> None:
    from process_improve.tool_spec import execute_tool_call

    result = execute_tool_call("covering_array", {"levels": numbered(20, 10)})
    assert result["error"].startswith("There are 19,000 combinations of levels to cover; the tool covers at most")


def test_the_coverage_tool_refuses_more_combinations_than_it_checks() -> None:
    from process_improve.tool_spec import execute_tool_call

    result = execute_tool_call("combination_coverage", {"runs": [{"x0": 0, "x1": 0}], "levels": numbered(2, 1000)})
    assert result["error"].startswith("There are 1,000,000 combinations of levels to check; the tool checks at most")


def test_the_tools_keep_each_level_as_given() -> None:
    """A level comes back as it was given, of its own type: 1 is not 1.0, and True is not 1."""
    from process_improve.tool_spec import execute_tool_call

    big = 2**53 + 1  # no float holds it
    levels = {"a": [big, 0.5, "x"], "b": [1, 2.5]}
    result = execute_tool_call("covering_array", {"levels": levels, "existing_runs": [{"a": big, "b": 1}]})
    assert result["design"][0] == {"a": big, "b": 1}
    assert {type(run["b"]) for run in result["design"]} == {int, float}
    assert execute_tool_call("combination_coverage", {"runs": result["design"], "levels": levels})["coverage"] == 1.0
    for given, held in (([True, 2], 1), ([0, 1], True)):
        result = execute_tool_call(
            "covering_array", {"levels": {"a": given, "b": [0, 1]}, "existing_runs": [{"a": held, "b": 0}]}
        )
        assert result["error"] == f"The factor 'a' has the level {held!r} in existing_runs, which is not in levels."


def test_the_tool_reads_an_empty_list_as_no_run_made() -> None:
    from process_improve.tool_spec import execute_tool_call

    tool_input = {"levels": BROWSERS, "random_state": 0}
    assert execute_tool_call("covering_array", {**tool_input, "existing_runs": []}) == execute_tool_call(
        "covering_array", tool_input
    )


def test_a_missing_level_in_the_runs_made_is_refused() -> None:
    made = pd.DataFrame({"x0": pd.array([0, None], dtype="Int64"), "x1": [0, 1], "x2": [1, 0]})
    with pytest.raises(ValueError, match="The factor 'x0' has the level <NA> in existing_runs, which is not in levels"):
        covering_array(numbered(3, 2), existing_runs=made)


def test_the_tools_pass_on_what_the_functions_refuse() -> None:
    from process_improve.tool_spec import execute_tool_call

    result = execute_tool_call("covering_array", {"levels": BROWSERS, "disallowed": [{"browser": "edge"}]})
    assert "which is not a level in levels" in result["error"]
    result = execute_tool_call("combination_coverage", {"runs": BROWSER_RUNS, "passed": [True]})
    assert "one True or False for each of the 12 runs" in result["error"]


@pytest.mark.parametrize(
    ("tool", "tool_input"),
    [
        ("covering_array", {"levels": BROWSERS, "strength": 4}),
        ("covering_array", {"levels": {"a": [0, 1, 0.5, "x"] * 3}}),
        ("covering_array", {"levels": BROWSERS, "seed": 1}),
        ("combination_coverage", {"runs": BROWSER_RUNS, "passed": [1] * 12}),
        ("combination_coverage", {"runs": []}),
        ("covering_array", {"levels": BROWSERS, "times": 4}),
        ("covering_array", {"levels": BROWSERS, "times": 0}),
        ("combination_coverage", {"runs": BROWSER_RUNS, "times": 0}),
    ],
)
def test_the_schemas_refuse_what_the_tools_do_not_take(tool: str, tool_input: dict) -> None:
    from process_improve.tool_safety import ToolInputInvalidError
    from process_improve.tool_spec import execute_tool_call

    with pytest.raises(ToolInputInvalidError):
        execute_tool_call(tool, tool_input)


def test_the_coverage_tool_lists_the_combinations_only_in_failing_runs() -> None:
    from process_improve.tool_spec import execute_tool_call

    passed = [not (run["browser"] == "firefox" and run["locale"] == "ja") for run in BROWSER_RUNS]
    result = execute_tool_call("combination_coverage", {"runs": BROWSER_RUNS, "passed": passed, "levels": BROWSERS})
    design = pd.DataFrame(BROWSER_RUNS)
    assert result["coverage"] == combination_coverage(design, levels=BROWSERS)
    expected = failing_combinations(design, passed)
    assert result["failing_combinations"] == expected.to_dict("records")
    assert {"browser": "firefox", "locale": "ja"} in [row["combination"] for row in result["failing_combinations"]]
    assert "failing_combinations" not in execute_tool_call("combination_coverage", {"runs": BROWSER_RUNS})


def test_the_coverage_tool_wants_the_same_factors_in_every_run() -> None:
    from process_improve.tool_spec import execute_tool_call

    runs = [*BROWSER_RUNS[:3], {"browser": "chrome"}]
    result = execute_tool_call("combination_coverage", {"runs": runs})
    assert result["error"] == "Run 3 does not name the same factors as run 0. Every run names every factor."


def test_the_tools_take_times() -> None:
    from process_improve.tool_spec import execute_tool_call

    built = execute_tool_call("covering_array", {"levels": BROWSERS, "disallowed": NOT_TOGETHER, "times": 2})
    design = pd.DataFrame(built["design"])
    assert fewest_runs_holding(design, BROWSERS, 2, NOT_TOGETHER) >= 2
    checked = execute_tool_call(
        "combination_coverage",
        {"runs": built["design"], "levels": BROWSERS, "disallowed": NOT_TOGETHER, "times": 2},
    )
    assert checked["coverage"] == 1.0
    once = execute_tool_call("combination_coverage", {"runs": BROWSER_RUNS, "levels": BROWSERS, "times": 2})
    assert once["coverage"] == combination_coverage(pd.DataFrame(BROWSER_RUNS), levels=BROWSERS, times=2) < 1.0
