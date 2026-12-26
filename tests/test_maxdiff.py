"""MaxDiff: the design of the sets, the counts, and the maximum-difference model (#1552)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.optimize import minimize
from statsmodels.discrete.conditional_models import ConditionalLogit

from process_improve.experiments.incomplete_blocks import _in_positions
from process_improve.sensory import _conditional_logit, maxdiff_analysis, maxdiff_counts, maxdiff_design
from process_improve.sensory._conditional_logit import (
    NoFiniteEstimateError,
    NotConvergedError,
    fit_conditional_logit,
)
from process_improve.sensory.maxdiff import _even_out, _nearly_balanced, _together

TRUE = np.array([0.9, 0.4, 0.1, -0.2, -0.4, -0.8])


def sum_of_squares(sets: list[list[int]], v: int) -> int:
    return int((_together(sets, v)[np.triu_indices(v, 1)] ** 2).sum())


def simulate(design: dict, scores: np.ndarray, n_respondents: int, rng: np.random.Generator, spread: float = 0.0):
    """Draw every respondent's choices from the maximum-difference model, on version 1 of the design.

    A respondent's scores are ``scores`` plus ``spread`` times standard normal noise. The pair
    with the largest utility plus Gumbel noise is a draw from the model's probabilities.
    """
    sets, k = design["sets"], design["items_per_set"]
    items = sets[sets["version"] == 1].sort_values(["set", "position"])["item"].to_numpy().reshape(-1, k) - 1
    p, q = np.nonzero(~np.eye(k, dtype=bool))
    own = scores + spread * rng.standard_normal((n_respondents, len(scores)))
    utility = own[:, items[:, p]] - own[:, items[:, q]]  # respondent by set by pair
    pick = np.argmax(utility + rng.gumbel(size=utility.shape), axis=2)
    row = np.arange(len(items))
    best, worst = items[row, p[pick]], items[row, q[pick]]
    frame = pd.DataFrame(
        {
            "respondent": np.repeat(np.arange(n_respondents), len(items) * k),
            "set": np.tile(np.repeat(row, k), n_respondents),
            "item": np.tile(items.ravel(), n_respondents),
        }
    )
    frame["best"] = frame["item"].to_numpy() == np.repeat(best.ravel(), k)
    frame["worst"] = frame["item"].to_numpy() == np.repeat(worst.ravel(), k)
    return frame


def tasks_of(data: pd.DataFrame, labels: list) -> list[tuple[np.ndarray, int, int, object]]:
    """Return each task's item numbers, its best, its worst and its respondent."""
    number = {label: i for i, label in enumerate(labels)}
    found = []
    for (respondent, _), frame in data.groupby(["respondent", "set"], sort=False):
        items = frame["item"].map(number).to_numpy()
        best = items[frame["best"].to_numpy().astype(bool)][0]
        worst = items[frame["worst"].to_numpy().astype(bool)][0]
        found.append((items, best, worst, respondent))
    return found


def log_likelihood(scores: np.ndarray, tasks: list) -> float:
    """Return the maximum-difference log-likelihood, written out from its definition."""
    total = 0.0
    for items, best, worst, _ in tasks:
        denominator = sum(math.exp(scores[i] - scores[j]) for i, j in itertools.permutations(items, 2))
        total += scores[best] - scores[worst] - math.log(denominator)
    return total


def task_score(scores: np.ndarray, task: tuple) -> np.ndarray:
    """Return the derivative of one task's log-likelihood with respect to every item's score."""
    items, best, worst, _ = task
    pairs = list(itertools.permutations(items, 2))
    weight = np.array([math.exp(scores[i] - scores[j]) for i, j in pairs])
    weight /= weight.sum()
    out = np.zeros(len(scores))
    out[best] += 1
    out[worst] -= 1
    for (i, j), w in zip(pairs, weight, strict=True):
        out[i] -= w
        out[j] += w
    return out


@pytest.fixture(scope="module")
def study() -> pd.DataFrame:
    """Twenty-five respondents on six items in ten sets of three, the items named by letters."""
    design = maxdiff_design(6, 10, 3, random_state=5)
    data = simulate(design, TRUE, 25, np.random.default_rng(11))
    data["item"] = data["item"].map(dict(enumerate("abcdef")))
    return data


# --------------------------------------------------------------------------- the design
def test_a_balanced_design_is_used_when_one_is_built():
    design = maxdiff_design(7, 7, 3, random_state=1)
    assert design["construction"].startswith("a balanced incomplete block design: ")
    assert design["balance"].loc["all"].to_dict() == {
        "shown_min": 3,
        "shown_max": 3,
        "together_min": 1,
        "together_max": 1,
        "position_min": 1,
        "position_max": 1,
    }
    assert (np.diag(design["concurrences"]) == 3).all()
    assert (design["position_frequency"].to_numpy() == 1).all()


@pytest.mark.parametrize(
    ("n_items", "n_sets", "items_per_set"),
    [(7, 8, 3), (10, 8, 5), (12, 9, 4), (5, 4, 2), (9, 12, 4), (20, 15, 5), (4, 2, 3), (16, 20, 4)],
)
def test_every_design_is_as_even_as_its_sizes_allow(n_items, n_sets, items_per_set):
    design = maxdiff_design(n_items, n_sets, items_per_set, random_state=3)
    sets, balance = design["sets"], design["balance"].loc["all"]
    assert len(sets) == n_sets * items_per_set
    by_set = sets.groupby("set")
    assert (by_set["item"].nunique() == items_per_set).all()
    assert all(sorted(frame["position"]) == list(range(1, items_per_set + 1)) for _, frame in by_set)
    showings = n_sets * items_per_set
    assert (balance["shown_min"], balance["shown_max"]) == (showings // n_items, -(-showings // n_items))
    shown = np.diag(design["concurrences"])
    positions = design["position_frequency"].to_numpy()
    assert (positions.min(axis=1) == shown // items_per_set).all()
    assert (positions.max(axis=1) == -(-shown // items_per_set)).all()
    assert (design["concurrences"].to_numpy() == design["concurrences"].to_numpy().T).all()
    pairs = design["concurrences"].to_numpy()[np.triu_indices(n_items, 1)]
    assert pairs.sum() == n_sets * items_per_set * (items_per_set - 1) // 2
    assert (balance["together_min"], balance["together_max"]) == (pairs.min(), pairs.max())


def test_a_design_that_cannot_be_balanced_says_how_even_it_is():
    design = maxdiff_design(12, 12, 4, random_state=1)  # r = 4 and lambda = 12/11: no balanced design
    assert design["construction"] == (
        "a search for evenly shown pairs: each pair of items is together 1 to 2 times, a regular graph design"
    )
    uneven = maxdiff_design(7, 8, 3, random_state=1)  # an item shown 3 or 4 times: not a regular graph design
    assert uneven["construction"] == "a search for evenly shown pairs: each pair of items is together 1 to 2 times"


@pytest.mark.slow
def test_a_balanced_design_that_is_not_built_is_searched_for():
    """Sixteen items in 24 sets of six could be balanced, each pair together 3 times; no construction here gives it."""
    design = maxdiff_design(16, 24, 6, random_state=1)
    assert design["construction"].startswith("a search for evenly shown pairs")
    balance = design["balance"].loc["all"]
    assert (balance["shown_min"], balance["shown_max"]) == (9, 9)
    assert balance["together_min"] >= 2
    assert balance["together_max"] <= 4


@pytest.mark.parametrize(("v", "b", "k", "together"), [(7, 7, 3, 1), (9, 12, 3, 1), (6, 10, 3, 2), (13, 13, 4, 1)])
def test_the_search_finds_a_balanced_design_by_itself(v, b, k, together):
    sets = _nearly_balanced(v, b, k, np.random.default_rng(1))
    assert (_together(sets, v)[np.triu_indices(v, 1)] == together).all()


def test_the_search_ends_where_no_swap_lowers_the_sum_of_squares():
    rng = np.random.default_rng(4)
    v, k = 10, 4
    sets = [rng.choice(v, k, replace=False).tolist() for _ in range(9)]
    shown = np.bincount(np.ravel(sets), minlength=v)
    before = sum_of_squares(sets, v)
    total = _even_out(sets, v, rng)
    assert total == sum_of_squares(sets, v) < before
    assert (np.bincount(np.ravel(sets), minlength=v) == shown).all()  # each item is shown as often as before
    assert all(len(set(s)) == k for s in sets)
    for a, c in itertools.combinations(range(len(sets)), 2):
        for i, j in itertools.product(range(k), repeat=2):
            x, y = sets[a][i], sets[c][j]
            if x in sets[c] or y in sets[a]:
                continue
            swapped = [list(s) for s in sets]
            swapped[a][i], swapped[c][j] = y, x
            assert sum_of_squares(swapped, v) >= total


def test_each_version_is_the_design_relabelled():
    design = maxdiff_design(9, 12, 4, n_versions=3, random_state=2)
    sets, balance = design["sets"], design["balance"]
    assert sets["version"].unique().tolist() == [1, 2, 3]
    assert balance.index.tolist() == [1, 2, 3, "all"]
    assert balance.loc[1].equals(balance.loc[2])
    assert balance.loc[1].equals(balance.loc[3])
    first, second = (
        sets[sets["version"] == version].drop(columns="version").reset_index(drop=True) for version in (1, 2)
    )
    assert not first.equals(second)
    assert np.diag(design["concurrences"]).sum() == 3 * 12 * 4
    assert design["position_frequency"].to_numpy().sum() == 3 * 12 * 4
    assert design["n_versions"] == 3


def test_the_design_is_reproducible_from_a_seed():
    one = maxdiff_design(10, 8, 5, n_versions=2, random_state=8)
    two = maxdiff_design(10, 8, 5, n_versions=2, random_state=8)
    other = maxdiff_design(10, 8, 5, n_versions=2, random_state=9)
    assert one["sets"].equals(two["sets"])
    assert not one["sets"].equals(other["sets"])


@pytest.mark.parametrize(
    ("arguments", "error", "match"),
    [
        ((7.5, 7, 3), TypeError, "n_items must be a whole number, not 7.5"),
        ((7, True, 3), TypeError, "n_sets must be a whole number, not True"),
        ((2, 2, 2), ValueError, "at least 3 items, not 2"),
        ((7, 7, 7), ValueError, "items_per_set must be from 2 to 6, not 7"),
        ((7, 7, 1), ValueError, "items_per_set must be from 2 to 6, not 1"),
        ((10, 2, 3), ValueError, "2 sets of 3 show 6 items in all, fewer than the 10 items: n_sets must be at least 5"),
        ((10, 2, 3, 9), ValueError, "fewer than the 10 items: n_sets must be at least 4 to show every item"),
        ((12, 3, 4), ValueError, "groups never shown together.*n_sets must be at least 4, or n_versions at least 2"),
        ((7, 7, 3, 0), ValueError, "n_versions must be at least 1, not 0"),
    ],
)
def test_sizes_that_cannot_be_a_study_are_refused(arguments, error, match):
    with pytest.raises(error, match=match):
        maxdiff_design(*arguments)


def groups_of(sets: pd.DataFrame, n_items: int) -> list[set[int]]:
    """Return the groups of items that the sets join, by a search outward from one item at a time."""
    shown = [set(frame["item"]) for _, frame in sets.groupby(["version", "set"])]
    left, groups = set(range(1, n_items + 1)), []
    while left:
        reached, ahead = set(), {min(left)}
        while ahead:
            reached |= ahead
            ahead = set().union(*(s for s in shown if s & ahead)) - reached
        groups.append(reached)
        left -= reached
    return groups


@pytest.mark.parametrize("sizes", [(9, 4, 3), (13, 4, 4), (20, 7, 4), (12, 12, 2)])
def test_the_items_of_a_small_design_are_connected_and_its_answers_are_analysed(sizes):
    """Sizes of which about half the designs fell into groups, whose answers maxdiff_analysis then refused (#1991)."""
    n_items, n_sets, items_per_set = sizes
    for seed in range(5):
        design = maxdiff_design(*sizes, random_state=seed)
        assert groups_of(design["sets"], n_items) == [set(range(1, n_items + 1))]
        shown = np.diag(design["concurrences"])
        showings = n_sets * items_per_set
        assert (shown.min(), shown.max()) == (showings // n_items, -(-showings // n_items))
        data = simulate(design, np.linspace(-0.5, 0.5, n_items), 60, np.random.default_rng(seed))
        assert np.isfinite(maxdiff_analysis(data)["scores"].to_numpy()).all()


@pytest.mark.slow
def test_every_design_connects_its_items_from_the_fewest_sets_that_can():
    """A set of k joins at most k - 1 items to the others, so v items take (v - 1) / (k - 1) sets, not one less."""
    for n_items, items_per_set in itertools.product(range(4, 31), range(2, 7)):
        if items_per_set >= n_items:
            continue
        fewest = math.ceil((n_items - 1) / (items_per_set - 1))
        for n_sets, seed in itertools.product((fewest, fewest + 1), range(5)):
            design = maxdiff_design(n_items, n_sets, items_per_set, random_state=seed)
            assert len(groups_of(design["sets"], n_items)) == 1, (n_items, n_sets, items_per_set, seed)
        with pytest.raises(ValueError, match=f"n_sets must be at least {fewest}"):
            maxdiff_design(n_items, fewest - 1, items_per_set)


@pytest.mark.parametrize(
    ("sizes", "n_versions"),
    # two versions of (6, 3, 2) are pairings drawn at random: some need the labels of two items exchanged to join
    [((6, 3, 2), 2), ((12, 3, 4), 2), ((13, 4, 4), 2), ((30, 4, 8), 2), ((20, 5, 4), 2), ((9, 3, 3), 4)],
)
def test_the_versions_together_connect_the_items_that_one_cannot(sizes, n_versions):
    """Each respondent sees few of the pairs; over the versions every item is joined, each version alike."""
    n_items, _, items_per_set = sizes
    for seed in range(20):
        design = maxdiff_design(*sizes, n_versions=n_versions, random_state=seed)
        sets, balance = design["sets"], design["balance"]
        assert len(groups_of(sets, n_items)) == 1
        assert (sets.groupby(["version", "set"])["item"].nunique() == items_per_set).all()
        assert all(balance.loc[1].equals(balance.loc[version]) for version in range(2, n_versions + 1))


def test_positions_are_even_for_any_layout():
    """An item shown r times is in each of the k positions floor(r / k) or ceil(r / k) times."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        v = int(rng.integers(4, 15))
        k = int(rng.integers(2, v))
        blocks = [tuple(rng.choice(v, k, replace=False).tolist()) for _ in range(int(rng.integers(1, 25)))]
        ordered = _in_positions(blocks)
        assert [sorted(block) for block in ordered] == [sorted(block) for block in blocks]
        counts = np.zeros((v, k), dtype=int)
        for block in ordered:
            counts[list(block), range(k)] += 1
        shown = counts.sum(axis=1)
        assert (counts.min(axis=1) == shown // k).all()
        assert (counts.max(axis=1) == -(-shown // k)).all()


# --------------------------------------------------------------------------- the counts
def test_the_counts_by_hand():
    data = pd.DataFrame(
        {
            "respondent": [1] * 6 + [2] * 6,
            "set": [1, 1, 2, 2, 3, 3] * 2,
            "item": ["a", "b", "a", "c", "b", "c"] * 2,
            "best": [1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1],
            "worst": [0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0],
        }
    )
    counts = maxdiff_counts(data)
    assert counts.index.tolist() == ["a", "b", "c"]
    assert counts["shown"].tolist() == [4, 4, 4]
    assert counts["best"].tolist() == [3, 2, 1]
    assert counts["worst"].tolist() == [1, 2, 3]
    assert counts["best_minus_worst"].tolist() == [2, 0, -2]
    assert counts["count_score"].tolist() == [0.5, 0.0, -0.5]


def test_the_counts_follow_the_scores(study):
    found = maxdiff_analysis(study)
    assert found["counts"].equals(maxdiff_counts(study))
    assert np.corrcoef(found["counts"]["count_score"], found["scores"]["score"])[0, 1] > 0.99
    assert found["counts"]["best"].sum() == found["counts"]["worst"].sum() == found["n_tasks"] == 250


# --------------------------------------------------------------------------- the model
def test_two_items_have_a_closed_form():
    """With two items the model is a logistic one: the difference of the scores is half the log of the odds."""
    n, first = 20, 15
    data = pd.DataFrame(
        {
            "respondent": np.repeat(np.arange(n), 2),
            "set": 1,
            "item": ["a", "b"] * n,
            "best": [1, 0] * first + [0, 1] * (n - first),
            "worst": [0, 1] * first + [1, 0] * (n - first),
        }
    )
    found = maxdiff_analysis(data, respondent=None)
    p = first / n
    score = math.log(p / (1 - p)) / 4
    std_error = math.sqrt(1 / (n * p * (1 - p))) / 4
    assert found["scores"]["score"].tolist() == pytest.approx([score, -score], abs=1e-9)
    assert found["scores"]["std_error"].tolist() == pytest.approx([std_error, std_error], abs=1e-9)
    z = stats.norm.ppf(0.975)
    assert found["scores"].loc["a", ["ci_low", "ci_high"]].tolist() == pytest.approx(
        [score - z * std_error, score + z * std_error]
    )
    assert found["log_likelihood"] == pytest.approx(first * math.log(p) + (n - first) * math.log(1 - p))
    assert found["log_likelihood_null"] == pytest.approx(n * math.log(0.5))


@pytest.mark.parametrize("seed", range(5))
def test_twice_the_difference_of_two_scores_is_the_log_of_the_odds(seed):
    """The factor of 2 that the module's notes state, from the counts of 24,000 simulated sets and no model (#1991)."""
    true = np.array([0.6, 0.2, -0.2, -0.6])
    design = maxdiff_design(4, 4, 3, random_state=1)
    data = simulate(design, true, 6000, np.random.default_rng(seed))
    scores = maxdiff_analysis(data)["scores"]["score"].to_numpy()
    items = data["item"].to_numpy()
    best, worst = items[data["best"]], items[data["worst"]]  # one of each per set, in the order of the sets
    assert len(best) == 24_000
    for i, j in itertools.combinations(range(4), 2):
        forward, reverse = ((best == a) & (worst == b) for a, b in ((i, j), (j, i)))
        log_odds = math.log(forward.sum() / reverse.sum())
        error = math.sqrt(1 / forward.sum() + 1 / reverse.sum())
        assert log_odds == pytest.approx(2 * (true[i] - true[j]), abs=4 * error)
        assert log_odds == pytest.approx(2 * (scores[i] - scores[j]), abs=4 * error)
        assert log_odds > scores[i] - scores[j] + 4 * error  # the difference itself is not the log of the odds


def test_the_scores_maximize_the_likelihood_written_from_its_definition(study):
    found = maxdiff_analysis(study)
    tasks = tasks_of(study, list("abcdef"))
    scores = found["scores"]["score"].to_numpy()
    assert scores.sum() == pytest.approx(0, abs=1e-12)
    assert found["log_likelihood"] == pytest.approx(log_likelihood(scores, tasks), abs=1e-9)
    assert found["log_likelihood_null"] == pytest.approx(log_likelihood(np.zeros(6), tasks), abs=1e-9)

    def negative(free: np.ndarray) -> float:
        return -log_likelihood(np.append(free, -free.sum()), tasks)

    best = minimize(negative, np.zeros(5), method="BFGS", options={"gtol": 1e-9})
    expected = np.append(best.x, -best.x.sum())
    assert scores == pytest.approx(expected, abs=1e-6)
    assert found["log_likelihood"] == pytest.approx(-best.fun, abs=1e-9)


def test_the_scores_and_standard_errors_against_an_independent_fit(study):
    """Fit statsmodels' conditional logit, on one row per ordered pair of each set's items."""
    found = maxdiff_analysis(study, respondent=None)
    coding = np.vstack([np.eye(5), -np.ones(5)])
    rows = []
    for number, (items, best, worst, _) in enumerate(tasks_of(study, list("abcdef"))):
        rows += [
            (number, int(i == best and j == worst), *(coding[i] - coding[j]))
            for i, j in itertools.permutations(items, 2)
        ]
    long = pd.DataFrame(rows)
    other = ConditionalLogit(long[1], long.iloc[:, 2:], groups=long[0]).fit(method="newton", tol=1e-12, disp=0)
    covariance = coding @ other.cov_params().to_numpy() @ coding.T
    assert found["scores"]["score"].to_numpy() == pytest.approx(coding @ other.params.to_numpy(), abs=1e-6)
    assert found["scores"]["std_error"].to_numpy() == pytest.approx(np.sqrt(np.diag(covariance)), abs=1e-6)
    assert found["covariance"].to_numpy() == pytest.approx(covariance, abs=1e-6)
    assert found["covariance"].index.tolist() == found["covariance"].columns.tolist() == list("abcdef")


def mixed_sizes(study: pd.DataFrame) -> pd.DataFrame:
    """Return the study with a fourth item added to every other set, never picked: sets of three and of four."""
    extra = []
    for (respondent, number), frame in study.groupby(["respondent", "set"]):
        if number % 2:
            missing = sorted(set("abcdef") - set(frame["item"]))[(respondent + number) % 3]
            extra.append({"respondent": respondent, "set": number, "item": missing, "best": False, "worst": False})
    return pd.concat([study, pd.DataFrame(extra)], ignore_index=True).sample(frac=1, random_state=1)


def test_the_clustered_standard_errors_by_the_sandwich_written_out(study):
    """Covariance = M (sum over respondents of s s') M G / (G - 1), s a respondent's summed score, M the model's."""
    for data in (study, mixed_sizes(study)):
        found = maxdiff_analysis(data)
        model = maxdiff_analysis(data, respondent=None)
        scores = found["scores"]["score"].to_numpy()
        assert scores == pytest.approx(model["scores"]["score"].to_numpy(), abs=1e-12)
        tasks = tasks_of(data, list("abcdef"))
        summed = np.zeros((25, 6))
        for task in tasks:
            summed[task[3]] += task_score(scores, task)
        assert summed.sum(axis=0) == pytest.approx(0, abs=1e-6)  # the likelihood is at its maximum
        m = model["covariance"].to_numpy()
        expected = m @ summed.T @ summed @ m * 25 / 24
        assert found["covariance"].to_numpy() == pytest.approx(expected, abs=1e-9)
        std_error = np.sqrt(np.diag(expected))
        assert found["scores"]["std_error"].to_numpy() == pytest.approx(std_error, abs=1e-9)
        t = stats.t.ppf(0.95, 24)
        ninety = maxdiff_analysis(data, conflevel=0.90)["scores"]
        assert ninety["ci_high"].to_numpy() == pytest.approx(scores + t * std_error, abs=1e-9)
        assert ninety["ci_low"].to_numpy() == pytest.approx(scores - t * std_error, abs=1e-9)


def test_sets_of_different_sizes_are_fitted_together(study):
    data = mixed_sizes(study)
    found = maxdiff_analysis(data)
    tasks = tasks_of(data, list("abcdef"))
    assert sorted({len(task[0]) for task in tasks}) == [3, 4]

    def negative(free: np.ndarray) -> float:
        return -log_likelihood(np.append(free, -free.sum()), tasks)

    best = minimize(negative, np.zeros(5), method="BFGS", options={"gtol": 1e-9})
    expected = np.append(best.x, -best.x.sum())
    assert found["scores"]["score"].to_numpy() == pytest.approx(expected, abs=1e-6)
    assert found["log_likelihood_null"] == pytest.approx(-125 * math.log(6) - 125 * math.log(12))


def test_the_order_of_the_rows_and_the_names_of_the_columns_do_not_matter(study):
    renamed = study.sample(frac=1, random_state=3).rename(
        columns={"respondent": "who", "set": "screen", "item": "claim", "best": "most", "worst": "least"}
    )
    found = maxdiff_analysis(study)
    again = maxdiff_analysis(
        renamed, item="claim", best="most", worst="least", task=["who", "screen"], respondent="who"
    )
    assert again["scores"].to_numpy() == pytest.approx(found["scores"].to_numpy(), abs=1e-10)
    assert again["scores"].index.name == "claim"
    one_column = renamed.assign(showing=renamed["who"].astype(str) + "/" + renamed["screen"].astype(str))
    single = maxdiff_analysis(one_column, item="claim", best="most", worst="least", task="showing", respondent="who")
    assert single["scores"].to_numpy() == pytest.approx(found["scores"].to_numpy(), abs=1e-10)


@pytest.mark.slow
def test_the_intervals_hold_the_scores_as_often_as_they_say():
    """Choices drawn from the model: 95% intervals, clustered or not, hold the true scores 95% of the time."""
    design = maxdiff_design(6, 10, 3, random_state=5)
    rng = np.random.default_rng(7)
    n, held, estimates = 400, np.zeros(2), []
    for _ in range(n):
        data = simulate(design, TRUE, 20, rng)
        for which, respondent in enumerate(("respondent", None)):
            scores = maxdiff_analysis(data, respondent=respondent)["scores"]
            held[which] += ((scores["ci_low"] <= TRUE) & (scores["ci_high"] >= TRUE)).mean()
        estimates.append(scores["score"].to_numpy())
    assert held / n == pytest.approx([0.95, 0.95], abs=0.02)
    assert np.mean(estimates, axis=0) == pytest.approx(TRUE, abs=0.03)


@pytest.mark.slow
def test_only_the_clustered_intervals_hold_when_respondents_differ():
    """Each respondent has scores of their own: the pooled scores are flatter, and need the clustered errors."""
    design = maxdiff_design(6, 10, 3, random_state=5)
    pooled = maxdiff_analysis(simulate(design, TRUE, 20000, np.random.default_rng(1), spread=0.8), respondent=None)
    target = pooled["scores"]["score"].to_numpy()  # what the pooled model estimates
    assert (np.abs(target) < np.abs(TRUE)).all()
    assert (np.argsort(target) == np.argsort(TRUE)).all()
    rng = np.random.default_rng(7)
    n, held = 400, np.zeros(2)
    for _ in range(n):
        data = simulate(design, TRUE, 20, rng, spread=0.8)
        for which, respondent in enumerate(("respondent", None)):
            scores = maxdiff_analysis(data, respondent=respondent)["scores"]
            held[which] += ((scores["ci_low"] <= target) & (target <= scores["ci_high"])).mean()
    assert held[0] / n == pytest.approx(0.95, abs=0.02)
    assert held[1] / n < 0.90


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(3))
def test_an_item_that_divides_the_respondents_is_ranked_too_low(seed):
    """The limit that the docstring states: the item with the highest average score comes second (#1991).

    Respondents differ about the first item alone, with a standard deviation of 3. Its true average is above
    the second item's, its pooled score is below, and the spread of its counts over the respondents shows why.
    """
    average = np.array([0.55, 0.5, 0.3, 0.3, 0.3, 0.3])
    design = maxdiff_design(6, 10, 3, random_state=seed)
    spread = np.array([3.0, 0, 0, 0, 0, 0])
    data = simulate(design, average, 20_000, np.random.default_rng(seed), spread=spread)
    scores = maxdiff_analysis(data)["scores"]
    error = np.hypot(*scores["std_error"].iloc[:2])
    assert scores["score"].iloc[1] - scores["score"].iloc[0] > 2 * error
    few = data[data["respondent"] < 200]
    own = pd.DataFrame({who: maxdiff_counts(rows)["count_score"] for who, rows in few.groupby("respondent")})
    each = own.std(axis=1)
    assert each.iloc[0] > 1.5 * each.iloc[1:].max()
    alike = maxdiff_analysis(simulate(design, average, 20_000, np.random.default_rng(seed)))["scores"]["score"]
    assert alike.iloc[0] > alike.iloc[1]  # with one taste the order is right


# --------------------------------------------------------------------------- refusals
def changed(study: pd.DataFrame, **columns) -> pd.DataFrame:
    out = study.copy()
    first = out.index[(out["respondent"] == 0) & (out["set"] == 0)]
    for name, values in columns.items():
        out.loc[first, name] = values
    return out


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"best": [True, True, False]}, "1 of the 250 sets do not show two or more different items with one picked"),
        ({"best": [False, False, False]}, r"the first is \{'respondent': 0, 'set': 0\}"),
        ({"worst": [True, True, True]}, "1 of the 250 sets"),
        ({"best": [True, False, False], "worst": [True, False, False]}, "1 of the 250 sets"),
        ({"item": ["a", "a", "b"]}, "1 of the 250 sets"),
        ({"best": [2, 0, 0]}, "Each value of 'best' must be 0 or 1"),
        ({"worst": ["yes", "no", "no"]}, "Each value of 'worst' must be 0 or 1"),
    ],
)
def test_choices_that_are_not_one_best_and_one_worst_are_refused(study, change, match):
    data = changed(study.astype({"best": object, "worst": object}), **change)
    for function in (maxdiff_counts, maxdiff_analysis):
        with pytest.raises(ValueError, match=match):
            function(data)


def test_a_set_of_one_item_is_refused(study):
    data = study[~((study["respondent"] == 0) & (study["set"] == 0)) | (study["best"])]
    with pytest.raises(ValueError, match="1 of the 250 sets"):
        maxdiff_counts(data)


def test_a_missing_column_is_named(study):
    with pytest.raises(ValueError, match=r"data has no column \['claim'\]; its columns are"):
        maxdiff_counts(study, item="claim")
    with pytest.raises(ValueError, match=r"data has no column \['panellist'\]"):
        maxdiff_analysis(study, respondent="panellist")
    with pytest.raises(ValueError, match="conflevel"):
        maxdiff_analysis(study, conflevel=1.5)


def test_items_never_shown_together_are_refused(study):
    other = study.copy()
    other["item"] = other["item"].str.upper()
    other["respondent"] += 100
    with pytest.raises(ValueError, match="The items fall into 2 groups never shown together"):
        maxdiff_analysis(pd.concat([study, other]))
    assert len(maxdiff_counts(pd.concat([study, other]))) == 12


def test_too_few_respondents_cannot_be_clustered_on(study):
    """Six items are five scores: five respondents give a clustered covariance of rank four, six one of rank five."""
    few = study[study["respondent"] < 5]
    with pytest.raises(ValueError, match="more respondents than the 5 values fitted, and there are 5; respondent=None"):
        maxdiff_analysis(few)
    assert np.isfinite(maxdiff_analysis(few, respondent=None)["scores"]["std_error"]).all()
    enough = maxdiff_analysis(study[study["respondent"] < 6])
    assert np.linalg.matrix_rank(enough["covariance"].to_numpy()) == 5
    assert (enough["scores"]["std_error"] > 0).all()


def test_a_task_must_be_one_respondents(study):
    shared = study.assign(panelist=study["respondent"])
    shared.loc[0, "panelist"] = 7
    with pytest.raises(ValueError, match="'panelist' is missing or changes within a task"):
        maxdiff_analysis(shared, respondent="panelist")
    unnamed = study.assign(panelist=study["respondent"].where(study["respondent"] > 0))
    with pytest.raises(ValueError, match="'panelist' is missing or changes within a task"):
        maxdiff_analysis(unnamed, respondent="panelist")


def test_data_with_no_rows_or_no_task_are_refused(study):
    with pytest.raises(ValueError, match=r"data must have rows, each with a value in \['respondent', 'set'\]"):
        maxdiff_counts(study.iloc[:0])
    with pytest.raises(ValueError, match="data must have rows, each with a value in"):
        maxdiff_analysis(study.assign(set=study["set"].where(study["set"] > 0)))


def test_scores_with_no_finite_estimate_are_refused_and_the_counts_remain(study):
    """Item a picked best every time it is shown: its score grows without limit."""
    data = study.copy()
    for _, frame in data.groupby(["respondent", "set"]):
        if "a" in frame["item"].to_numpy():
            was_best = frame.index[frame["best"]][0]
            now_best = frame.index[frame["item"] == "a"][0]
            if frame.loc[now_best, "worst"]:  # a was the worst: the old best becomes the worst
                data.loc[now_best, "worst"] = False
                data.loc[was_best, "worst"] = True
            data.loc[was_best, "best"] = False
            data.loc[now_best, "best"] = True
    with pytest.raises(NoFiniteEstimateError, match="The scores have no finite estimate: the items split into two"):
        maxdiff_analysis(data)
    counts = maxdiff_counts(data)
    assert counts.loc["a", "best"] == counts.loc["a", "shown"]


def splits_in_two(tasks: list) -> bool:
    """Return whether some two groups of the items have every best in the first and every worst in the second.

    Every split is tried. A set with items of the first group must have its best there, and a set
    with items of the second its worst there.
    """
    items = sorted(set().union(*(set(shown) for shown, *_ in tasks)))
    for size in range(1, len(items)):
        for first in map(set, itertools.combinations(items, size)):
            if all(
                (first.isdisjoint(shown) or best in first) and (first.issuperset(shown) or worst not in first)
                for shown, best, worst, _ in tasks
            ):
                return True
    return False


def test_the_refusal_is_exact_on_small_studies():
    """Three to six sets of three of four items, picked at random: refused when two such groups exist, and only then."""
    rng = np.random.default_rng(8)
    refused = 0
    for _ in range(150):
        rows = []
        for number in range(rng.integers(3, 7)):
            shown = rng.choice(4, 3, replace=False)
            best, worst = rng.choice(shown, 2, replace=False)
            rows += [(number, item, item == best, item == worst) for item in shown]
        data = pd.DataFrame(rows, columns=["set", "item", "best", "worst"])
        tasks = tasks_of(data.assign(respondent=0), sorted(data["item"].unique()))
        if splits_in_two(tasks):
            refused += 1
            with pytest.raises(NoFiniteEstimateError):
                maxdiff_analysis(data, task="set", respondent=None)
        else:
            scores = maxdiff_analysis(data, task="set", respondent=None)["scores"]["score"].to_numpy()
            assert sum(task_score(scores, task) for task in tasks) == pytest.approx(0, abs=1e-8)
    assert 25 < refused < 125  # both cases are well tried


def test_choices_that_follow_one_ranking_are_refused(study):
    """Every best the highest of its set in one ranking, every worst the lowest: ties in no set, a limit in none."""
    data = study.copy()
    rank = data["item"].map({letter: place for place, letter in enumerate("abcdef")})
    by_task = rank.groupby([data["respondent"], data["set"]])
    data["best"], data["worst"] = rank == by_task.transform("min"), rank == by_task.transform("max")
    with pytest.raises(NoFiniteEstimateError):
        maxdiff_analysis(data)
    first = data.index[(data["respondent"] == 0) & (data["set"] == 0)]
    data.loc[first, ["best", "worst"]] = data.loc[first, ["worst", "best"]].to_numpy()  # one set answered backwards
    scores = maxdiff_analysis(data)["scores"]["score"]
    assert list(scores.sort_values(ascending=False).index) == list("abcdef")


def test_a_fit_that_runs_out_of_steps_says_so(study, monkeypatch):
    monkeypatch.setattr(_conditional_logit, "MAX_STEPS", 1)
    with pytest.raises(NotConvergedError, match="did not settle in 1 Newton steps"):
        maxdiff_analysis(study)


def test_a_newton_step_that_overshoots_is_halved(monkeypatch):
    """Three tasks of three, one row far from the others: the full step leaves the maximum behind."""
    x = np.array(
        [
            [-0.3, 3.6],
            [-4.5, -0.7],
            [0.6, 1.1],
            [0.8, 0.5],
            [-0.7, 0.8],
            [0.9, -0.7],
            [0.2, -1.3],
            [1.6, 30.0],
            [0.2, -0.9],
        ]
    )
    picked = np.tile([False, False, True], 3)

    def minus_log_likelihood(beta: np.ndarray) -> float:
        utility = (x @ beta).reshape(3, 3)
        return float((np.log(np.exp(utility).sum(axis=1)) - utility[:, 2]).sum())

    fit = fit_conditional_logit(x, np.array([0, 3, 6]), picked)
    other = minimize(minus_log_likelihood, np.zeros(2), method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-14})
    assert fit["coefficients"] == pytest.approx(other.x, abs=1e-6)
    assert fit["log_likelihood"] == pytest.approx(-other.fun, abs=1e-12)
    monkeypatch.setattr(_conditional_logit, "MIN_FRACTION", 2.0)  # no halving: the steps run away
    with pytest.raises(np.linalg.LinAlgError):
        fit_conditional_logit(x, np.array([0, 3, 6]), picked)


def test_the_logit_refuses_a_column_that_never_differs_within_a_task():
    """The second column is 0.3 in one task and 0.7 in the other: rounding must not let it pass as determined."""
    x = np.array([[1.0, 0.3], [0.0, 0.3], [1.0, 0.7], [0.0, 0.7], [1.0, 0.3], [0.0, 0.3]])
    picked = np.array([True, False, False, True, True, False])
    with pytest.raises(np.linalg.LinAlgError, match="the data do not determine every coefficient"):
        fit_conditional_logit(x, np.array([0, 2, 4]), picked)


def test_the_logit_does_not_depend_on_the_units_of_a_column():
    """One column in units a million times smaller: its coefficient and covariances scale, nothing else moves."""
    rng = np.random.default_rng(3)
    x, starts = rng.normal(size=(90, 2)), np.arange(0, 90, 3)
    picked = np.zeros(90, dtype=bool)
    picked[starts + rng.integers(0, 3, 30)] = True
    units = np.array([1.0, 1e6])
    fit, other = fit_conditional_logit(x, starts, picked), fit_conditional_logit(x * units, starts, picked)
    assert other["coefficients"] * units == pytest.approx(fit["coefficients"], rel=1e-9)
    assert other["covariance"] * np.outer(units, units) == pytest.approx(fit["covariance"], rel=1e-9)
    assert other["log_likelihood"] == pytest.approx(fit["log_likelihood"], rel=1e-12)


def test_the_logit_does_not_depend_on_a_level_common_to_a_task():
    """A hundred million added to a column: within a task nothing differs, so nothing may move."""
    rng = np.random.default_rng(3)
    x, starts = rng.normal(size=(90, 2)), np.arange(0, 90, 3)
    picked = np.zeros(90, dtype=bool)
    picked[starts + rng.integers(0, 3, 30)] = True
    fit, other = (
        fit_conditional_logit(x, starts, picked),
        fit_conditional_logit(x + np.array([0.0, 1e8]), starts, picked),
    )
    assert other["coefficients"] == pytest.approx(fit["coefficients"], rel=1e-6)
    assert other["covariance"] == pytest.approx(fit["covariance"], rel=1e-6)
    assert other["log_likelihood"] == pytest.approx(fit["log_likelihood"], rel=1e-9)


def test_a_small_difference_that_goes_the_other_way_is_not_overlooked():
    """Nine tasks pick 1 over 0 and one picks 0 over a billionth: the maximum is finite, near log(18e9).

    The likelihood is nearly flat there (the standard error is in the tens of thousands), so the
    coefficient is found to a small fraction of that, not to many digits.
    """
    x = np.array([1.0, 0.0] * 9 + [1e-9, 0.0])[:, None]
    picked = np.array([True, False] * 9 + [False, True])
    fit = fit_conditional_logit(x, np.arange(0, 20, 2), picked)
    assert fit["coefficients"][0] == pytest.approx(np.log(18e9), abs=0.05)
    assert fit["covariance"][0, 0] ** 0.5 > 1e4
    b = np.log(18e9)
    assert fit["log_likelihood"] == pytest.approx(-9 * np.log1p(np.exp(-b)) - np.log1p(np.exp(1e-9 * b)), abs=1e-10)


def test_the_logit_refuses_columns_the_data_do_not_determine():
    x = np.array([[1.0, 2.0], [0.0, 0.0], [2.0, 4.0], [0.0, 0.0]])  # the second column is twice the first
    with pytest.raises(np.linalg.LinAlgError, match="the data do not determine every coefficient"):
        fit_conditional_logit(x, np.array([0, 2]), np.array([True, False, False, True]))
