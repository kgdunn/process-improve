"""Stepwise selection by p-value: forward, backward and mixed (#1588).

The search is checked against a textbook's worked example, against the partial F tests of statsmodels,
and against a plain search written here, which shares no code with the package's. The error rate a
result reports is checked on responses of pure noise drawn here.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy import stats

from process_improve.experiments import analyze_experiment
from process_improve.experiments._analyses import model_selection as ms
from process_improve.experiments.reference_catalogue import reference_experiments
from process_improve.tool_safety import ToolInputInvalidError
from process_improve.tool_spec import execute_tool_call

DIRECTIONS = ("forward", "backward", "mixed")

#: The heat given out by 13 cements against the percent of four compounds in each (Woods, Steinour and
#: Starke 1932), the worked example of stepwise regression in Draper and Smith (1998), chapter 15.
CEMENT = pd.DataFrame(
    {
        "x1": [7, 1, 11, 11, 7, 11, 3, 1, 2, 21, 1, 11, 10],
        "x2": [26, 29, 56, 31, 52, 55, 71, 31, 54, 47, 40, 66, 68],
        "x3": [6, 15, 8, 8, 6, 9, 17, 22, 18, 4, 23, 9, 8],
        "x4": [60, 52, 20, 47, 33, 22, 6, 44, 22, 26, 34, 12, 12],
        "y": [78.5, 74.3, 104.3, 87.6, 95.9, 109.2, 102.7, 72.5, 93.1, 115.9, 83.8, 113.3, 109.4],
    },
    dtype=float,
)

#: A 2^3 factorial run twice, written out: 16 runs.
TWO_CUBED_TWICE = pd.DataFrame(
    [
        [-1, -1, -1], [1, -1, -1], [-1, 1, -1], [1, 1, -1], [-1, -1, 1], [1, -1, 1], [-1, 1, 1], [1, 1, 1],
        [-1, -1, -1], [1, -1, -1], [-1, 1, -1], [1, 1, -1], [-1, -1, 1], [1, -1, 1], [-1, 1, 1], [1, 1, 1],
    ],
    columns=list("ABC"),
    dtype=float,
)  # fmt: skip

#: A 3 x 2 factorial run twice, written out: a catalyst of three kinds, and a temperature.
KINDS_TWICE = pd.DataFrame(
    {
        "kind": ["a", "b", "c", "a", "b", "c", "a", "b", "c", "a", "b", "c"],
        "T": [-1.0, -1, -1, 1, 1, 1, -1, -1, -1, 1, 1, 1],
    }
)


def _thresholds(direction: str, level: float) -> dict[str, float]:
    """Return the thresholds a direction takes, each at ``level``."""
    return {"forward": {"p_enter": level}, "backward": {"p_leave": level}}.get(
        direction, {"p_enter": level, "p_leave": level}
    )


def _select(data: pd.DataFrame, direction: str | None = None, **keywords: Any) -> dict[str, Any]:  # noqa: ANN401
    return analyze_experiment(
        data, response_column="y", analysis_type="model_selection", criterion="p_value", direction=direction, **keywords
    )["model_selection"]


def _reactor() -> pd.DataFrame:
    """Box, Hunter and Hunter's 2^5 reactor experiment (1978, Table 12.1), from the reference catalogue."""
    (case,) = [e for e in reference_experiments("box-hunter-hunter-1978") if e["name"] == "bhh-reactor-2-5"]
    return pd.DataFrame(case["runs"]["rows"], columns=case["runs"]["columns"]).drop(columns="No.").astype(float)


# ---------------------------------------------------------------------------
# A plain search, by least squares, that shares no code with the package's
# ---------------------------------------------------------------------------


def _plain_p(smaller: np.ndarray, larger: np.ndarray, y: np.ndarray) -> float:
    """Return the p-value of the F test of what the columns of ``larger`` add to those of ``smaller``."""

    def left_over(x: np.ndarray) -> float:
        residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
        return float(residual @ residual)

    added, left = larger.shape[1] - smaller.shape[1], len(y) - larger.shape[1]
    ratio = ((left_over(smaller) - left_over(larger)) / added) / (left_over(larger) / left)
    return float(stats.f.sf(ratio, added, left))


def _plain_search(
    columns: dict[str, np.ndarray], parents: dict[str, set[str]], y: np.ndarray, direction: str, level: float
) -> set[str]:
    """Search one term at a time, as a textbook describes it; ``columns`` holds each term's own columns."""

    def matrix(model: set[str]) -> np.ndarray:
        return np.column_stack([np.ones(len(y)), *(columns[name] for name in columns if name in model)])

    model = set(columns) if direction == "backward" else set()
    for _ in range(100):
        if direction != "forward":
            free = [name for name in model if not any(name in parents[other] for other in model)]
            leaving = {name: _plain_p(matrix(model - {name}), matrix(model), y) for name in free}
            if leaving and max(leaving.values()) > level:
                model.remove(max(leaving, key=leaving.__getitem__))
                continue
        if direction != "backward":
            ready = [name for name in columns if name not in model and parents[name] <= model]
            entering = {name: _plain_p(matrix(model), matrix(model | {name}), y) for name in ready}
            if entering and min(entering.values()) < level:
                model.add(min(entering, key=entering.__getitem__))
                continue
        return model
    raise AssertionError("the plain search did not end")


def _two_level_terms(design: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict[str, set[str]]]:
    """Return each term's column and its parents: the main effects and two-factor interactions of numeric factors."""
    columns = {name: design[[name]].to_numpy() for name in design.columns}
    parents: dict[str, set[str]] = {name: set() for name in design.columns}
    for a, b in itertools.combinations(design.columns, 2):
        columns[f"{a}:{b}"] = (design[a] * design[b]).to_numpy()[:, None]
        parents[f"{a}:{b}"] = {a, b}
    return columns, parents


def _within(reported: float, counted: float, draws: int) -> bool:
    """Whether a rate counted here on ``draws`` responses is within four standard errors of the one reported."""
    error = np.sqrt(reported * (1 - reported) * (1 / draws + 1 / ms._NOISE_DRAWS))
    return abs(reported - counted) < 4 * error


# ---------------------------------------------------------------------------
# The textbook's example
# ---------------------------------------------------------------------------


def test_the_cement_data_take_the_path_the_textbook_prints() -> None:
    """Draper and Smith (1998), section 15.2: x4 enters, then x1, then x2, and x4 leaves.

    The book prints the F of each step: 22.80, 108.22 and 5.03 to enter, and 1.86 for x4 once x1 and
    x2 are both in. Their degrees of freedom are 1 and 11, 10, 9 and 9.
    """
    found = _select(CEMENT, "mixed", model="main_effects", p_enter=0.10, p_leave=0.10)
    assert [(step["action"], step["term"]) for step in found["steps"]] == [
        ("enter", "x4"),
        ("enter", "x1"),
        ("enter", "x2"),
        ("leave", "x4"),
    ]
    printed = [(22.80, 11), (108.22, 10), (5.03, 9), (1.86, 9)]
    for step, (ratio, left) in zip(found["steps"], printed, strict=True):
        assert stats.f.isf(step["p_value"], 1, left) == pytest.approx(ratio, abs=0.005)
    assert found["selected_terms"] == ["x1", "x2"]
    assert found["selected_formula"] == "y ~ x1 + x2"
    assert found["r_squared"] == pytest.approx(0.9787, abs=5e-5)  # the book's 97.87%
    assert (found["criterion"], found["direction"]) == ("p_value", "mixed")
    assert (found["p_enter"], found["p_leave"]) == (0.10, 0.10)
    assert "criterion_value" not in found


def test_forward_keeps_what_mixed_removes_and_backward_ends_where_mixed_does() -> None:
    """Going forward a term never leaves: x4 stays, though x1 and x2 together have made it redundant."""
    forward = _select(CEMENT, "forward", model="main_effects", p_enter=0.10)
    assert forward["selected_terms"] == ["x1", "x2", "x4"]
    assert (forward["p_enter"], forward["p_leave"]) == (0.10, None)
    backward = _select(CEMENT, "backward", model="main_effects", p_leave=0.10)
    assert [(step["action"], step["term"]) for step in backward["steps"]] == [("leave", "x3"), ("leave", "x4")]
    assert backward["selected_terms"] == ["x1", "x2"]
    assert (backward["p_enter"], backward["p_leave"]) == (None, 0.10)


def test_the_thresholds_are_the_significance_level_and_the_direction_mixed_unless_given() -> None:
    """At 0.05 the cement search stops after x4 and x1: x2 would enter at 0.0517."""
    found = _select(CEMENT, model="main_effects")
    assert (found["direction"], found["p_enter"], found["p_leave"]) == ("mixed", 0.05, 0.05)
    assert found["selected_terms"] == ["x1", "x4"]
    at_ten = _select(CEMENT, model="main_effects", significance_level=0.10)
    assert (at_ten["p_enter"], at_ten["p_leave"]) == (0.10, 0.10)
    assert at_ten["selected_terms"] == ["x1", "x2"]


# ---------------------------------------------------------------------------
# A designed experiment, and the tests of each step
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_the_reactor_search_ends_at_the_five_largest_effects_from_either_end(direction: str) -> None:
    """Box, Hunter and Hunter's reactor: catalyst, temperature, concentration and two interactions.

    Those five are the largest of the effects the book's Table 12.1b prints, by a factor of 2.5 over
    the next. AICc keeps three terms more.
    """
    found = _select(_reactor(), direction, model="interactions")
    assert found["selected_terms"] == [
        "catalyst",
        "temperature",
        "concentration",
        "catalyst:temperature",
        "temperature:concentration",
    ]
    by_aicc = analyze_experiment(
        _reactor(), response_column="y", model="interactions", analysis_type="model_selection"
    )["model_selection"]
    assert set(found["selected_terms"]) < set(by_aicc["selected_terms"])
    assert len(by_aicc["selected_terms"]) == 8


@pytest.mark.parametrize(("direction", "level"), [("forward", 0.05), ("backward", 0.05), ("mixed", 0.25)])
def test_the_p_value_of_each_step_is_the_partial_f_test_of_statsmodels(direction: str, level: float) -> None:
    """Each step compares the model before it with the model after it."""
    runs = _reactor()
    found = _select(runs, direction, model="interactions", **_thresholds(direction, level))
    factors = [name for name in runs.columns if name != "y"]
    every = [*factors, *(f"{a}:{b}" for a, b in itertools.combinations(factors, 2))]
    model = set(every) if direction == "backward" else set()
    assert len(found["steps"]) >= 5
    for number, step in enumerate(found["steps"], start=1):
        after = model ^ {step["term"]}
        assert step["step"] == number
        assert step["action"] == ("enter" if len(after) > len(model) else "leave")
        smaller, larger = sorted((model, after), key=len)
        fits = [smf.ols("y ~ " + (" + ".join(sorted(terms)) or "1"), runs).fit() for terms in (smaller, larger)]
        assert step["p_value"] == pytest.approx(fits[1].compare_f_test(fits[0])[1], rel=1e-8)
        model = after
    assert sorted(model) == sorted(found["selected_terms"])


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_the_search_is_the_plain_one_on_responses_with_real_effects(direction: str) -> None:
    """Responses with two real effects among noise: the package's search and the plain one keep the same terms."""
    columns, parents = _two_level_terms(TWO_CUBED_TWICE)
    rng = np.random.default_rng(1588)
    for _ in range(12):
        y = 1.2 * TWO_CUBED_TWICE.A.to_numpy() - 0.9 * columns["A:B"][:, 0] + rng.standard_normal(16)
        found = _select(TWO_CUBED_TWICE.assign(y=y), direction, model="interactions", **_thresholds(direction, 0.1))
        assert set(found["selected_terms"]) == _plain_search(columns, parents, y, direction, 0.1)


def test_the_search_does_not_depend_on_the_units_of_the_factors_or_of_the_response() -> None:
    """Every test is of a term no other term is built on, so coding the factors changes none of them."""
    coded = _reactor()
    actual = coded.assign(feed=12.5 + 2.5 * coded.feed, temperature=160 + 20 * coded.temperature, y=32 + 1.8 * coded.y)
    for direction in DIRECTIONS:
        one, other = (_select(runs, direction, model="interactions") for runs in (coded, actual))
        assert one["selected_terms"] == other["selected_terms"]
        assert [step["term"] for step in one["steps"]] == [step["term"] for step in other["steps"]]
        assert [step["p_value"] for step in one["steps"]] == pytest.approx(
            [step["p_value"] for step in other["steps"]], rel=1e-7
        )
        assert one["familywise_error_rate"] == other["familywise_error_rate"]


# ---------------------------------------------------------------------------
# Heredity, blocks, categories and mixtures
# ---------------------------------------------------------------------------


def test_an_interaction_enters_only_after_both_its_main_effects() -> None:
    """A response that is the interaction alone: forward finds nothing, and backward keeps it with its parents."""
    runs = TWO_CUBED_TWICE.assign(
        y=10 + 4 * TWO_CUBED_TWICE.A * TWO_CUBED_TWICE.B + np.random.default_rng(3).normal(0, 0.5, 16)
    )
    assert _select(runs, "forward", model="interactions")["selected_terms"] == []
    assert _select(runs, "mixed", model="interactions")["selected_formula"] == "y ~ 1"
    backward = _select(runs, "backward", model="interactions")
    assert backward["selected_terms"] == ["A", "B", "A:B"]
    assert all(step["term"] not in ("A", "B") for step in backward["steps"])


def test_the_blocks_stay_in_every_model_and_in_every_test() -> None:
    """A block effect larger than the noise: the tests are those of models that hold the blocks."""
    rng = np.random.default_rng(11)
    runs = TWO_CUBED_TWICE.set_axis(["P", "Q", "R"], axis=1).assign(Block=np.repeat([1, 2], 8))
    runs["y"] = 20 + 3 * runs.P + 6 * (runs.Block == 2) + rng.normal(0, 0.6, 16)
    found = _select(runs, "forward", model="main_effects")
    assert found["selected_formula"] == "y ~ Block + P"
    (step,) = found["steps"]
    with_p, without = (smf.ols(formula, runs).fit() for formula in ("y ~ C(Block) + P", "y ~ C(Block)"))
    assert step["p_value"] == pytest.approx(with_p.compare_f_test(without)[1], rel=1e-8)
    assert step["p_value"] < smf.ols("y ~ P", runs).fit().pvalues["P"] / 100  # without the blocks: far weaker


def test_a_categorical_factor_enters_whole_by_the_test_of_all_its_levels() -> None:
    rng = np.random.default_rng(5)
    runs = KINDS_TWICE.assign(y=np.repeat([0.0, 2.0, 5.0], 1).tolist() * 4 + rng.normal(0, 0.5, 12))
    found = _select(runs, "forward", model="main_effects")
    assert found["selected_terms"] == ["kind"]
    (step,) = found["steps"]
    by_levels = smf.ols("y ~ C(kind)", runs).fit()
    assert step["p_value"] == pytest.approx(by_levels.f_pvalue, rel=1e-8)  # 2 and 9 degrees of freedom
    assert by_levels.df_model == 2


def test_a_scheffe_model_keeps_its_linear_blending_terms_and_tests_the_blends() -> None:
    """A simplex-centroid design run twice, with one real binary blend."""
    points = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5], [1 / 3] * 3])
    runs = pd.DataFrame(np.vstack([points, points]), columns=["x1", "x2", "x3"])
    rng = np.random.default_rng(8)
    runs["y"] = 10 * runs.x1 + 12 * runs.x2 + 9 * runs.x3 + 20 * runs.x1 * runs.x2 + rng.normal(0, 0.4, 14)
    found = _select(runs, "mixed", model="scheffe_quadratic")
    assert found["selected_formula"] == "y ~ -1 + x1 + x2 + x3 + x1:x2"
    (step,) = found["steps"]
    blended, linear = (smf.ols(f"y ~ -1 + x1 + x2 + x3{more}", runs).fit() for more in (" + x1:x2", ""))
    assert step["p_value"] == pytest.approx(blended.compare_f_test(linear)[1], rel=1e-8)
    assert 0.05 < found["familywise_error_rate"] < 0.20  # three blends are tried at the first step


@pytest.mark.parametrize("first", ["A", "Twin"])
def test_of_two_terms_with_the_same_p_value_the_one_named_first_is_kept(first: str) -> None:
    """Twin is A moved a million-millionth of the way to B: its p-value is A's, to nine digits and more."""
    runs = TWO_CUBED_TWICE[["A", "B"]].copy()
    y = 5 + 3 * runs.A + np.random.default_rng(5).normal(0, 0.3, 16)
    left_by_a = y - np.polyval(np.polyfit(runs.A, y, 1), runs.A)
    runs["Twin"] = runs.A + 1e-12 * runs.B * np.sign(runs.B @ left_by_a)
    factors = [first, *(name for name in ("A", "Twin") if name != first)]
    score = ms._Scorer(runs, y.to_numpy(), ms._candidate_terms(factors, "main_effects"), "aicc")
    none = score.residual(frozenset(), y.to_numpy())
    p_values = [
        ms._partial_p(none, score.residual(frozenset({name}), y.to_numpy()), 16, float(y @ y)) for name in factors
    ]
    assert p_values[0] != p_values[1], "the two differ"
    assert p_values[0] == pytest.approx(p_values[1], rel=ms._SAME_P), "by less than two equal p-values may"
    forward = ms._by_p_value(score, y.to_numpy(), frozenset(), ms._PValues("forward", 0.05, 0.05, 0.05))
    assert forward[0] == {first}, "from none: the first named enters, and the other then adds nothing"
    backward = ms._by_p_value(score, y.to_numpy(), frozenset(factors), ms._PValues("backward", 0.05, 0.05, 0.05))
    assert backward[0] == {first}, "from both: the later named leaves"


# ---------------------------------------------------------------------------
# The error rate: how often the search selects a term from pure noise
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("direction", "level"), [("forward", 0.05), ("mixed", 0.05), ("mixed", 0.20), ("backward", 0.05)]
)
def test_the_error_rate_reported_is_the_fraction_of_noise_the_plain_search_selects_from(
    direction: str, level: float
) -> None:
    """Pure noise on a design written out in full: the rate the result gives is the one counted here."""
    columns, parents = _two_level_terms(TWO_CUBED_TWICE)
    reported = _select(
        TWO_CUBED_TWICE.assign(y=np.arange(16.0) % 5), direction, model="interactions", **_thresholds(direction, level)
    )["familywise_error_rate"]
    noise = np.random.default_rng(20261203).standard_normal((800, 16))
    counted = np.mean([bool(_plain_search(columns, parents, y, direction, level)) for y in noise])
    assert _within(reported, counted, len(noise))
    assert reported > 1.5 * level, "the search takes the best of several tests, so it is well above the threshold"


@pytest.mark.parametrize("direction", ["forward", "mixed"])
@pytest.mark.parametrize("level", [0.05, 0.10])
def test_the_p_enter_for_the_significance_level_holds_the_error_rate_at_the_level(direction: str, level: float) -> None:
    """With that ``p_enter``, the plain search selects a term from noise in the stated fraction of studies."""
    columns, parents = _two_level_terms(TWO_CUBED_TWICE)
    runs = TWO_CUBED_TWICE.assign(y=np.arange(16.0) % 5)
    first = _select(runs, direction, model="interactions", significance_level=level)
    p_enter = first["p_enter_for_significance_level"]
    assert level / 3 < p_enter < level  # three main effects may enter first: below the level, above Bonferroni's
    again = _select(runs, direction, model="interactions", significance_level=level, p_enter=p_enter)
    assert again["familywise_error_rate"] == pytest.approx(level, abs=1 / ms._NOISE_DRAWS)
    noise = np.random.default_rng(20261204).standard_normal((2000, 16))
    counted = np.mean([bool(_plain_search(columns, parents, y, direction, p_enter)) for y in noise])
    assert _within(level, counted, len(noise))


@pytest.mark.parametrize("direction", ["forward", "mixed"])
def test_a_search_from_no_term_selects_one_from_noise_exactly_when_its_first_step_enters_one(direction: str) -> None:
    """The rate is counted at the first step alone; here each response's search is run to its end."""
    runs = TWO_CUBED_TWICE.assign(y=np.arange(16.0) % 5)
    reported = _select(runs, direction, model="interactions", **_thresholds(direction, 0.15))["familywise_error_rate"]
    score = ms._Scorer(runs, runs.y.to_numpy(), ms._candidate_terms(list("ABC"), "interactions"), "aicc")
    rule = ms._PValues(direction, 0.15, 0.15, 0.05)
    noise = np.random.default_rng([16, len(score.terms)]).standard_normal((ms._NOISE_DRAWS, 16))
    searched = [bool(ms._by_p_value(score, draw, frozenset(), rule)[0]) for draw in noise]
    assert reported == np.mean(searched)


def _backward_cases() -> dict[str, tuple[pd.DataFrame, str, tuple[str, ...]]]:
    rng = np.random.default_rng(3)
    two_five = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=5)), columns=list("ABDEF"))
    axial = np.vstack([2 * np.eye(3), -2 * np.eye(3), np.zeros((4, 3))])
    blocked = two_five.iloc[:16, 1:].assign(Block=np.tile(["b1", "b2", "b3", "b4"], 4))
    return {
        "2^5, interactions": (two_five, "interactions", ()),
        "a half fraction, main effects": (two_five[two_five.prod(axis=1) > 0], "main_effects", ()),
        "a central composite design, quadratic": (
            pd.DataFrame(np.vstack([TWO_CUBED_TWICE.iloc[:8], axial]), columns=list("ABD")),
            "quadratic",
            (),
        ),
        "runs at random, quadratic": (pd.DataFrame(rng.uniform(-1, 1, (24, 4)), columns=list("ABDE")), "quadratic", ()),
        "2^4 in four blocks": (blocked, "interactions", ("C(Block)",)),
    }


@pytest.mark.parametrize("case", list(_backward_cases()))
@pytest.mark.parametrize("p_leave", [0.05, 0.3])
def test_backward_searches_run_together_end_as_each_does_alone(case: str, p_leave: float) -> None:
    """Every response's search takes its step at the same time, by updating one fit; alone, each model is refitted."""
    design, model, blocks = _backward_cases()[case]
    factors = [name for name in design.columns if name != "Block"]
    score = ms._Scorer(design, np.zeros(len(design)), ms._candidate_terms(factors, model), "aicc", blocks)
    start = score.together()
    assert start is not None
    noise = np.random.default_rng(7).standard_normal((120, len(design)))
    rule = ms._PValues("backward", p_leave, p_leave, 0.05)
    alone = [bool(ms._by_p_value(score, draw, start, rule)[0]) for draw in noise]
    assert ms._kept_backward(score, noise, start, p_leave).tolist() == alone
    assert 0 < sum(alone) < len(alone) or p_leave == 0.3


def test_backward_with_a_categorical_factor_searches_each_response_of_noise_alone() -> None:
    """Terms of several columns go the slower way; the rate is still the one the plain search counts."""
    runs = KINDS_TWICE.assign(y=np.arange(12.0) % 5)
    found = _select(runs, "backward", model="interactions", p_leave=0.10)
    dummies = np.column_stack([runs.kind == "b", runs.kind == "c"]).astype(float)
    columns = {"kind": dummies, "T": runs[["T"]].to_numpy(), "kind:T": dummies * runs[["T"]].to_numpy()}
    parents = {"kind": set(), "T": set(), "kind:T": {"kind", "T"}}
    noise = np.random.default_rng(20261205).standard_normal((1500, 12))
    counted = np.mean([bool(_plain_search(columns, parents, y, "backward", 0.10)) for y in noise])
    assert _within(found["familywise_error_rate"], counted, len(noise))
    assert found["p_enter_for_significance_level"] is None


def test_a_search_with_no_term_to_choose_selects_none_and_has_no_error() -> None:
    """The one factor changes with the blocks, so no model is better for it: backward starts from no term."""
    runs = pd.DataFrame({"P": np.repeat([-1.0, 1.0], 6), "Block": np.repeat(["b1", "b2"], 6), "y": np.arange(12.0) % 5})
    for direction in DIRECTIONS:
        rule = ms.selection_rule("p_value", direction, None, None, 0.05)
        found = ms._run_model_selection(runs, "y", ["P"], "main_effects", rule, blocks=("C(Block)",))["model_selection"]
        assert (found["selected_terms"], found["steps"], found["familywise_error_rate"]) == ([], [], 0.0)
        assert found["selected_formula"] == "y ~ C(Block)"


def test_the_error_rate_is_the_same_on_every_call_and_does_not_depend_on_the_response() -> None:
    """The noise is a fixed table for the runs and the candidates: the rate is a property of the design."""
    rng = np.random.default_rng(0)
    rates = [
        _select(TWO_CUBED_TWICE.assign(y=response), "mixed", model="interactions")["familywise_error_rate"]
        for response in (rng.standard_normal(16), 50 + 9 * TWO_CUBED_TWICE.A + rng.standard_normal(16))
    ]
    assert rates[0] == rates[1]
    np.random.seed(123)  # noqa: NPY002 - the global state must not matter
    assert (
        _select(TWO_CUBED_TWICE.assign(y=rng.standard_normal(16)), "mixed", model="interactions")[
            "familywise_error_rate"
        ]
        == rates[0]
    )


def test_a_search_through_more_models_than_the_scorer_keeps_gives_the_same_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs = KINDS_TWICE.assign(y=np.arange(12.0) % 5)
    kept = _select(runs, "backward", model="interactions")
    monkeypatch.setattr(ms, "_MOST_KEPT", 0)  # every basis is dropped as soon as the next is worked out
    assert _select(runs, "backward", model="interactions") == kept


# ---------------------------------------------------------------------------
# What is refused
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("keywords", "message"),
    [
        ({"criterion": "cp"}, "criterion must be one of aicc, aic, bic, p_value; got 'cp'"),
        ({"criterion": "p_value", "direction": "stepwise"}, "direction must be one of forward, backward, mixed"),
        ({"criterion": "p_value", "p_enter": 0.0}, "p_enter must be a number in (0, 1); got 0.0"),
        ({"criterion": "p_value", "p_leave": 1.0}, "p_leave must be a number in (0, 1); got 1.0"),
        ({"criterion": "p_value", "p_enter": "0.05"}, "p_enter must be a number in (0, 1); got '0.05'"),
        ({"criterion": "p_value", "p_enter": float("nan")}, "p_enter must be a number in (0, 1); got nan"),
        (
            {"criterion": "p_value", "p_enter": 0.10, "p_leave": 0.05},
            "direction='mixed' needs p_enter <= p_leave; got p_enter=0.1 and p_leave=0.05",
        ),
        (
            {"criterion": "p_value", "direction": "forward", "p_leave": 0.1},
            "p_leave=0.1: a search with criterion='p_value' and direction='forward' does not use it",
        ),
        (
            {"criterion": "p_value", "direction": "backward", "p_enter": 0.1},
            "p_enter=0.1: a search with criterion='p_value' and direction='backward' does not use it",
        ),
        (
            {"direction": "forward", "p_enter": 0.1},
            "direction='forward', p_enter=0.1: a search with criterion='aicc' does not use them",
        ),
        ({"criterion": "bic", "p_leave": 0.1}, "p_leave=0.1: a search with criterion='bic' does not use it"),
    ],
)
def test_an_option_the_search_cannot_use_is_refused(keywords: dict[str, Any], message: str) -> None:
    """Whatever the analysis asked for: an option left to pass would look as if it had been applied."""
    for analysis in ("model_selection", "anova"):
        with pytest.raises(ValueError, match="^" + message.replace("(", r"\(").replace(")", r"\)")):
            analyze_experiment(CEMENT, response_column="y", model="main_effects", analysis_type=analysis, **keywords)


def test_backward_is_refused_where_the_runs_cannot_fit_every_term() -> None:
    """Eight runs, six terms and the intercept: one residual degree of freedom, and the search needs two."""
    runs = TWO_CUBED_TWICE.iloc[:8].assign(y=[550.0, 669, 604, 650, 633, 642, 601, 635])
    with pytest.raises(ValueError, match="direction='backward' starts from every candidate term, which 8 run"):
        _select(runs, "backward", model="interactions")
    assert _select(runs, "forward", model="interactions", p_enter=0.2)["selected_terms"] == ["A"]


def test_a_formula_without_an_intercept_must_keep_a_term() -> None:
    """The response is the interaction, which the formula does not hold: neither term enters."""
    runs = TWO_CUBED_TWICE[["A", "B"]].assign(y=TWO_CUBED_TWICE.A * TWO_CUBED_TWICE.B + 0.01 * TWO_CUBED_TWICE.C)
    with pytest.raises(ValueError, match="No term of the model is selected by its p-value with 16 run"):
        _select(runs, "forward", model="y ~ A + B - 1")


def test_the_other_criteria_are_reached_by_the_same_keyword() -> None:
    """AIC and BIC, which the search has always had, and no keyword of the search by p-value in their result."""
    for criterion in ("aicc", "aic", "bic"):
        found = analyze_experiment(
            CEMENT, response_column="y", model="main_effects", analysis_type="model_selection", criterion=criterion
        )["model_selection"]
        assert found["criterion"] == criterion
        assert np.isfinite(found["criterion_value"])
        assert not {"steps", "familywise_error_rate", "p_enter", "p_leave"} & set(found)


# ---------------------------------------------------------------------------
# The tool
# ---------------------------------------------------------------------------


def test_the_tool_passes_the_search_on_and_refuses_a_threshold_out_of_range() -> None:
    request = {
        "design_matrix": CEMENT.to_dict("records"),
        "response_column": "y",
        "model": "main_effects",
        "analysis_type": "model_selection",
        "criterion": "p_value",
        "p_enter": 0.10,
        "p_leave": 0.10,
    }
    found = execute_tool_call("analyze_experiment", request)["model_selection"]
    assert found["selected_terms"] == ["x1", "x2"]
    assert found == _select(CEMENT, model="main_effects", p_enter=0.10, p_leave=0.10)
    with pytest.raises(ToolInputInvalidError, match="p_enter\n  Input should be greater than 0"):
        execute_tool_call("analyze_experiment", {**request, "p_enter": 0})
    backward = execute_tool_call("analyze_experiment", {**request, "direction": "backward", "p_enter": None})
    assert backward["model_selection"]["selected_terms"] == ["x1", "x2"]
