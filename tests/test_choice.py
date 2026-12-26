"""Discrete choice experiments: the D-error, the design of the sets, and the conditional logit fit (#1551)."""

from __future__ import annotations

import functools
import itertools
import warnings
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.discrete.conditional_models import ConditionalLogit

from process_improve.experiments.factor import Factor
from process_improve.sensory import (
    NoFiniteEstimateError,
    choice_analysis,
    choice_d_error,
    choice_design,
    choice_latent_class,
    choice_mixed_logit,
)
from process_improve.sensory.choice import _d_error, _exchange, _information, _is_allowed, _model, _rows, _start

ABC = [{"name": name, "type": "categorical", "levels": [1, 2, 3]} for name in "ABC"]
EFFECTS = np.array([[1, 0], [0, 1], [-1, -1]])
#: Zwerina, Huber and Kuhfeld (1996), Table 1: nine sets of three profiles, attributes A, B and C of three levels.
MAIN_EFFECTS = (
    "111 222 333 122 233 311 133 211 322 213 321 132 221 332 113 232 313 121 312 123 231 323 131 212 331 112 223"
)
INTERACTION = (
    "232 223 111 311 222 123 112 131 313 212 333 221 133 332 231 213 121 132 323 331 312 122 233 321 113 211 322"
)
BALANCED = "213 132 311 322 213 331 223 332 233 212 113 121 312 113 321 133 232 321 121 221 112 123 131 311 222 313 231"
#: The paper's second set of part-worths: -1, 0 and 1 for the three levels of each attribute, no interaction.
BETA_1 = [-1, 0, -1, 0, -1, 0]

PRODUCT = [
    Factor(name="brand", type="categorical", levels=["a", "b", "c"]),
    Factor(name="pack", type="categorical", levels=["small", "large"]),
    Factor(name="price", low=2.0, high=4.0, levels=[2.0, 3.0, 4.0]),
]
TRUE = pd.Series([0.5, -0.1, -0.3, -0.6], index=["brand[a]", "brand[b]", "pack[small]", "price"])


def published(design: str) -> pd.DataFrame:
    """Return one of the paper's designs as rows of set, A, B and C."""
    profiles = design.split()
    return pd.DataFrame(
        {"set": np.repeat(np.arange(1, 10), 3), **{name: [int(p[i]) for p in profiles] for i, name in enumerate("ABC")}}
    )


def with_interaction(design: str) -> np.ndarray:
    """Return the paper's model with the A by B interaction: six main-effect columns and four products, by set."""
    levels = np.array([[int(c) - 1 for c in profile] for profile in design.split()])
    a, b, c = (EFFECTS[levels[:, i]] for i in range(3))
    return np.hstack([a, b, c, np.einsum("ij,ik->ijk", a, b).reshape(27, 4)]).reshape(9, 3, 10)


def simulate(sets: pd.DataFrame, beta: np.ndarray, n: int, rng: np.random.Generator, spread: float = 0.0):
    """Return every respondent's pick from every set: the profile with the highest utility plus a Gumbel error."""
    x = _rows(sets, _model(PRODUCT), "set")[0]
    per_set = int(sets.groupby("set").size().iloc[0])
    own = beta + spread * rng.standard_normal((n, len(beta)))  # each respondent's part-worths
    utility = (own @ x.T + rng.gumbel(size=(n, len(x)))).reshape(n, -1, per_set)
    picked = (utility == utility.max(axis=2, keepdims=True)).astype(int)
    data = pd.concat([sets] * n, ignore_index=True)
    return data.assign(respondent=np.repeat(np.arange(n), len(x)), choice=picked.ravel())


@pytest.fixture(scope="module")
def pilot() -> pd.DataFrame:
    """Thirty respondents on eight sets of three made with no knowledge of the part-worths."""
    design = choice_design(PRODUCT, 8, 3, random_state=3)
    return simulate(design["sets"], TRUE.to_numpy(), 30, np.random.default_rng(4))


# --------------------------------------------------------------------------- the D-error
def test_the_published_d_error_of_a_main_effects_design():
    """Table 1, first panel: 0.192 with every profile equally likely. Table 2: variances .222, covariances -.111."""
    assert choice_d_error(published(MAIN_EFFECTS), ABC) == pytest.approx(27**-0.5, rel=1e-12)
    assert round(choice_d_error(published(MAIN_EFFECTS), ABC), 3) == 0.192
    x = _rows(published(MAIN_EFFECTS), _model(ABC), "set")[0].reshape(9, 3, 6)
    covariance = np.linalg.inv(_information(x, np.zeros((1, 6))).sum(axis=1)[0])
    assert covariance[:2, :2] == pytest.approx(np.array([[2, -1], [-1, 2]]) / 9)


@pytest.mark.parametrize(
    ("design", "beta", "d_error", "largest_probability"),
    [
        (INTERACTION, np.zeros(10), 0.306, None),
        (INTERACTION, np.r_[BETA_1, np.zeros(4)], 0.630, 0.690),
        (BALANCED, np.zeros(10), 0.365, None),
        (BALANCED, np.r_[BETA_1, np.zeros(4)], 0.399, 0.474),
    ],
)
def test_the_published_d_errors_with_an_interaction(design, beta, d_error, largest_probability):
    """Table 1, second and third panels, at both sets of part-worths, with the average of each set's largest chance."""
    x = with_interaction(design)
    information = _information(x, beta[None])
    assert round(float(_d_error(information.sum(axis=1))), 3) == d_error
    if largest_probability is not None:
        utility = x @ beta
        chance = np.exp(utility) / np.exp(utility).sum(axis=1, keepdims=True)
        assert round(float(chance.max(axis=1).mean()), 3) == largest_probability


def test_the_published_d_error_of_the_main_effects_within_the_interaction_model():
    """Table 2: 0.239 for the six main effects of the design that also estimates the interaction."""
    covariance = np.linalg.inv(_information(with_interaction(INTERACTION), np.zeros((1, 10))).sum(axis=1)[0])
    assert round(float(np.linalg.det(covariance[:6, :6]) ** (1 / 6)), 3) == 0.239
    assert np.round(covariance[6:, 6:].diagonal(), 3).tolist() == [0.630, 0.556, 0.667, 0.630]


def test_the_information_by_its_definition():
    """The covariance of the profiles' rows under the choice probabilities, set by set."""
    rng = np.random.default_rng(0)
    x, beta = rng.normal(size=(4, 3, 5)), rng.normal(size=5)
    total = np.zeros((5, 5))
    for rows in x:
        p = np.exp(rows @ beta) / np.exp(rows @ beta).sum()
        centred = rows - p @ rows
        total += centred.T @ np.diag(p) @ centred
    assert _information(x, beta[None]).sum(axis=1)[0] == pytest.approx(total)


def test_the_d_error_is_the_geometric_mean_of_the_variances_only_without_correlation():
    """The K-th root of the determinant of the covariance, worked out here from the coded rows (#1991).

    With no preference each profile of a set is as likely as the others, so the information of the set is
    the covariance of its rows, each with the same weight.
    """
    two_levels = [{"name": name, "type": "categorical", "levels": ["-", "+"]} for name in "AB"]
    foldover = pd.DataFrame({"set": [1, 1, 2, 2], "A": list("-+-+"), "B": list("-++-")})
    three_levels = [{"name": "A", "type": "categorical", "levels": [1, 2, 3]}]
    pairs = pd.DataFrame({"set": [1, 1, 2, 2, 3, 3], "A": [1, 2, 1, 3, 2, 3]})
    signs, effects = {"-": [1.0], "+": [-1.0]}, dict(zip([1, 2, 3], EFFECTS.tolist(), strict=True))
    for sets, attributes, code, uncorrelated in (
        (foldover, two_levels, signs, True),
        (pairs, three_levels, effects, False),
    ):
        names = [attribute["name"] for attribute in attributes]
        rows = np.hstack([np.array([code[level] for level in sets[name]], dtype=float) for name in names])
        information = sum(
            np.cov(rows[(sets["set"] == number).to_numpy()].T, bias=True) for number in sets["set"].unique()
        )
        covariance = np.linalg.inv(information)
        geometric_mean = np.prod(np.diag(covariance)) ** (1 / len(covariance))
        d_error = choice_d_error(sets, attributes)
        assert d_error == pytest.approx(np.linalg.det(covariance) ** (1 / len(covariance)), rel=1e-12)
        if uncorrelated:
            assert covariance[0, 1] == pytest.approx(0.0, abs=1e-12)
            assert d_error == pytest.approx(geometric_mean, rel=1e-12)
        else:
            assert d_error < 0.95 * geometric_mean


def test_sets_that_do_not_determine_a_part_worth_have_an_infinite_d_error():
    sets = published(MAIN_EFFECTS).assign(C=1)
    assert choice_d_error(sets, ABC) == np.inf


def test_the_bayesian_d_error_against_plain_monte_carlo():
    prior = np.diag([0.3, 0.2, 0.3, 0.2, 0.3, 0.2])
    found = choice_d_error(published(MAIN_EFFECTS), ABC, BETA_1, prior, random_state=1)
    x = _rows(published(MAIN_EFFECTS), _model(ABC), "set")[0].reshape(9, 3, 6)
    draws = np.random.default_rng(2).multivariate_normal(BETA_1, prior, 200_000)
    assert found == pytest.approx(float(_d_error(_information(x, draws).sum(axis=1))), rel=0.005)
    assert found > choice_d_error(published(MAIN_EFFECTS), ABC, BETA_1)  # the average of a convex function


def test_a_prior_by_name_in_any_order():
    labelled = pd.Series(BETA_1, index=["A[1]", "A[2]", "B[1]", "B[2]", "C[1]", "C[2]"])
    by_position = choice_d_error(published(MAIN_EFFECTS), ABC, BETA_1)
    assert choice_d_error(published(MAIN_EFFECTS), ABC, labelled[::-1]) == by_position
    covariance = pd.DataFrame(np.diag(np.arange(1, 7) / 10), index=labelled.index, columns=labelled.index)
    shuffled = covariance.iloc[::-1, ::-1]
    assert choice_d_error(published(MAIN_EFFECTS), ABC, labelled, shuffled, random_state=1) == choice_d_error(
        published(MAIN_EFFECTS), ABC, BETA_1, covariance.to_numpy(), random_state=1
    )


# --------------------------------------------------------------------------- the design
def test_the_search_comes_within_two_percent_of_the_least_d_error_known():
    design = choice_design(ABC, 9, 3, random_state=1)
    assert 27**-0.5 - 1e-12 <= design["d_error"] < 1.02 * 27**-0.5
    assert design["d_error"] == pytest.approx(choice_d_error(design["sets"], ABC))
    assert design["probabilities"].to_numpy() == pytest.approx(1 / 3)


@pytest.mark.slow
def test_a_design_for_part_worths_expected_beats_one_that_takes_them_as_zero():
    """At the paper's second part-worths its utility-neutral design has a D-error of 0.377."""
    neutral = choice_d_error(published(MAIN_EFFECTS), ABC, BETA_1)
    assert round(neutral, 3) == 0.377
    design = choice_design(ABC, 9, 3, prior_mean=BETA_1, random_state=1)
    assert design["d_error"] < 0.75 * neutral
    assert design["d_error"] == pytest.approx(choice_d_error(design["sets"], ABC, BETA_1))
    by_set = design["probabilities"].groupby(design["sets"]["set"])
    assert by_set.sum().to_numpy() == pytest.approx(1)
    assert by_set.max().mean() < 0.69  # the choices are closer than in the paper's utility-neutral design


def test_the_search_ends_where_no_change_of_one_level_helps():
    model, rng = _model(ABC), np.random.default_rng(5)
    beta = np.array([BETA_1], dtype=float)
    design, value = _exchange(model, _start(model, (6, 3), [], rng), beta, [])
    for s, j, a, level in itertools.product(range(6), range(3), range(3), range(3)):
        trial = design.copy()
        trial[s, j, a] = level
        if len({tuple(profile) for profile in trial[s]}) == 3:
            x = np.concatenate([EFFECTS[trial[..., i]] for i in range(3)], axis=-1)
            assert float(_d_error(_information(x, beta).sum(axis=1))) >= value * (1 - 1e-9)


def test_a_bayesian_design_reports_its_d_error_on_a_fresh_sample(monkeypatch):
    monkeypatch.setattr("process_improve.sensory.choice._STARTS_BAYES", 2)
    prior = np.eye(6) * 0.1
    design = choice_design(ABC, 9, 3, prior_mean=BETA_1, prior_covariance=prior, random_state=2)
    again = choice_d_error(design["sets"], ABC, BETA_1, prior, random_state=8)
    assert design["d_error"] == pytest.approx(again, rel=0.01)
    assert design["d_error"] > choice_d_error(design["sets"], ABC, BETA_1)


def test_a_level_common_to_a_set_changes_nothing(pilot):
    """A price of a hundred million and a bit: within a set only the bit differs, and no digit may be lost."""
    design = choice_design(PRODUCT, 8, 3, random_state=3)["sets"]
    far = [*PRODUCT[:2], Factor(name="price", low=1e8 + 2, high=1e8 + 4, levels=[1e8 + 2, 1e8 + 3, 1e8 + 4])]
    moved = design.assign(price=design["price"] + 1e8)
    assert choice_d_error(moved, far, TRUE) == pytest.approx(choice_d_error(design, PRODUCT, TRUE), rel=1e-6)
    near, there = (
        choice_analysis(pilot, PRODUCT, price="price"),
        choice_analysis(pilot.assign(price=pilot["price"] + 1e8), far, price="price"),
    )
    assert there["coefficients"].to_numpy() == pytest.approx(near["coefficients"].to_numpy(), rel=1e-6)
    assert there["part_worths"]["std_error"].to_numpy() == pytest.approx(near["part_worths"]["std_error"], rel=1e-6)
    assert there["willingness_to_pay"].to_numpy() == pytest.approx(near["willingness_to_pay"].to_numpy(), rel=1e-6)


def test_part_worths_so_large_that_choices_are_certain_are_refused(monkeypatch):
    """The sets determine the part-worths, so the reason given is the prior, not the number of sets."""
    monkeypatch.setattr("process_improve.sensory.choice._STARTS_BAYES", 2)
    design = choice_design(PRODUCT, 8, 3, random_state=3)["sets"]
    with pytest.raises(ValueError, match="some choices are certain, to the precision of the arithmetic"):
        choice_d_error(design, PRODUCT, 40 * np.array([1, -1, 1, -1]))
    with pytest.raises(ValueError, match="give a prior_mean or a prior_covariance nearer zero"):
        choice_design(PRODUCT, 8, 3, prior_covariance=100 * np.eye(4), random_state=1)


def test_a_d_error_that_rests_on_a_few_far_points_of_the_prior_says_so():
    """With a standard deviation of 1.5 the average differs by a quarter from one sample to the next."""
    design = choice_design(PRODUCT, 8, 3, random_state=3)["sets"]
    with pytest.warns(RuntimeWarning, match=r"is uncertain: .* over the 4096 points sampled is \d+% of it"):
        choice_d_error(design, PRODUCT, prior_covariance=1.5**2 * np.eye(4), random_state=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        steady = [choice_d_error(design, PRODUCT, prior_covariance=0.25 * np.eye(4), random_state=s) for s in range(4)]
    assert max(steady) / min(steady) < 1.005


def test_the_layout_of_a_design():
    design = choice_design(PRODUCT, 8, 3, random_state=3)
    sets = design["sets"]
    assert list(sets.columns) == ["set", "profile", "brand", "pack", "price"]
    assert sets["set"].tolist() == np.repeat(np.arange(1, 9), 3).tolist()
    assert sets["profile"].tolist() == [1, 2, 3] * 8
    assert set(sets["brand"]) <= {"a", "b", "c"}
    assert set(sets["price"]) <= {2.0, 3.0, 4.0}
    assert sets["price"].dtype == float
    assert not sets.duplicated(["set", "brand", "pack", "price"]).any()
    assert design["parameters"] == ["brand[a]", "brand[b]", "pack[small]", "price"]
    assert design["prior_mean"].tolist() == [0, 0, 0, 0]
    assert (design["n_choice_sets"], design["profiles_per_set"]) == (8, 3)


@pytest.fixture
def few_starts(monkeypatch) -> None:
    """Five starts of the search for one guess, where the quality of the design is not what is tested."""
    monkeypatch.setattr("process_improve.sensory.choice._STARTS_LOCAL", 5)


@pytest.mark.usefixtures("few_starts")
def test_forbidden_combinations_are_left_out():
    forbidden = [{"brand": "a", "price": 2.0}, {"pack": "large", "price": 4.0, "brand": "c"}]
    sets = choice_design(PRODUCT, 10, 3, forbidden=forbidden, random_state=3)["sets"]
    assert not ((sets["brand"] == "a") & (sets["price"] == 2.0)).any()
    assert not ((sets["brand"] == "c") & (sets["pack"] == "large") & (sets["price"] == 4.0)).any()
    assert ((sets["brand"] == "a") & (sets["price"] > 2.0)).any()
    one = choice_design(PRODUCT, 10, 3, forbidden={"brand": "b", "pack": "large"}, random_state=3)["sets"]
    assert not ((one["brand"] == "b") & (one["pack"] == "large")).any()
    assert _is_allowed(np.array([[0, 0, 0], [0, 0, 1]]), [(np.array([0, 2]), np.array([0, 0]))]).tolist() == [
        False,
        True,
    ]


@pytest.mark.usefixtures("few_starts")
def test_the_design_is_reproducible_from_a_seed():
    first = choice_design(PRODUCT, 8, 2, prior_mean=TRUE, random_state=6)
    again = choice_design(PRODUCT, 8, 2, prior_mean=TRUE, random_state=6)
    other = choice_design(PRODUCT, 8, 2, prior_mean=TRUE, random_state=7)
    pd.testing.assert_frame_equal(first["sets"], again["sets"])
    assert not first["sets"].equals(other["sets"])


@pytest.mark.parametrize(
    ("arguments", "error", "match"),
    [
        ({"attributes": []}, ValueError, "attributes must be a sequence of one or more"),
        ({"attributes": {"name": "A"}}, ValueError, "attributes must be a sequence of one or more"),
        ({"attributes": [*ABC, ABC[0]]}, ValueError, "The attributes' names must differ"),
        ({"attributes": [*ABC, {"name": "A[1]", "low": 0, "high": 1}]}, ValueError, "part-worths. names must differ"),
        ({"attributes": [{"name": "x", "type": "mixture"}]}, ValueError, "must be categorical or continuous"),
        ({"attributes": [{"name": "x", "low": 1, "high": 2, "levels": [1, 1]}]}, ValueError, "two or more different"),
        ({"n_choice_sets": 9.0}, TypeError, "n_choice_sets must be a whole number"),
        ({"profiles_per_set": True}, TypeError, "profiles_per_set must be a whole number"),
        ({"profiles_per_set": 1}, ValueError, "profiles_per_set must be at least 2"),
        ({"n_choice_sets": 2}, ValueError, "cannot determine 6 part-worths: at least 3 sets are needed"),
        ({"prior_mean": [1, 2]}, ValueError, "prior_mean must hold a finite number for each of the 6"),
        ({"prior_mean": pd.Series([0.0] * 6, index=list("abcdef"))}, ValueError, "must be labelled by the part-worths"),
        ({"prior_mean": [np.nan] * 6}, ValueError, "prior_mean must hold a finite number"),
        ({"prior_covariance": np.eye(5)}, ValueError, "prior_covariance must hold a finite number"),
        ({"prior_covariance": -np.eye(6)}, ValueError, "must be a covariance matrix"),
        ({"prior_covariance": np.triu(np.ones((6, 6)))}, ValueError, "must be a covariance matrix"),
        ({"forbidden": [{"D": 1}]}, ValueError, "A forbidden combination names 'D'"),
        ({"forbidden": [{"A": 4}]}, ValueError, "gives 'A' the level 4"),
        ({"forbidden": [{}]}, ValueError, "must be a dict of attribute to level"),
        (
            {"attributes": ABC[:2], "profiles_per_set": 9, "forbidden": [{"A": 1, "B": 1}]},
            ValueError,
            "too few profiles are allowed",
        ),
        ({"forbidden": [{"A": 3}]}, ValueError, r"leave no profiles that tell the part-worths \['A\[1\]', 'A\[2\]'\]"),
        ({"interactions": [("A", "B")], "forbidden": [{"A": 1, "B": 1}]}, ValueError, r"\[.*'A\[1\]:B\[1\]'"),
        ({"interactions": "A,B"}, TypeError, "interactions must be a list of pairs"),
        ({"interactions": ("A", "B")}, ValueError, r"""in a list such as \[\("a", "b"\)\]; got 'A'"""),
        ({"opt_out": "no"}, TypeError, "opt_out must be True or False"),
    ],
)
@pytest.mark.usefixtures("few_starts")
def test_designs_that_cannot_be_made_are_refused(arguments, error, match):
    with pytest.raises(error, match=match):
        choice_design(**{"attributes": ABC, "n_choice_sets": 9, "profiles_per_set": 3, "random_state": 1} | arguments)


def test_a_search_that_finds_no_design_says_so(monkeypatch):
    monkeypatch.setattr("process_improve.sensory.choice._determines", lambda _sets: False)
    monkeypatch.setattr("process_improve.sensory.choice._STARTS_LOCAL", 1)
    with pytest.raises(ValueError, match="No design found in 9 sets of 3 determines all 6 part-worths"):
        choice_design(ABC, 9, 3, random_state=1)


# --------------------------------------------------------------------------- the analysis
def test_two_profiles_have_a_closed_form():
    """Twenty answers, 15 for the first brand: the part-worths differ by log(3), with the variance of a log odds."""
    data = pd.DataFrame(
        {
            "respondent": np.repeat(np.arange(20), 2),
            "set": 1,
            "brand": ["ours", "theirs"] * 20,
            "choice": [1, 0] * 15 + [0, 1] * 5,
        }
    )
    brand = [{"name": "brand", "type": "categorical", "levels": ["ours", "theirs"]}]
    found = choice_analysis(data, brand, respondent=None)
    worth = found["part_worths"]
    assert worth["part_worth"].tolist() == pytest.approx([np.log(3) / 2, -np.log(3) / 2], abs=1e-9)
    assert worth["std_error"].tolist() == pytest.approx([np.sqrt(1 / 15 + 1 / 5) / 2] * 2, abs=1e-9)
    assert worth.loc[("brand", "ours"), "ci_high"] == pytest.approx(
        np.log(3) / 2 + stats.norm.ppf(0.975) * np.sqrt(1 / 15 + 1 / 5) / 2
    )
    assert found["log_likelihood"] == pytest.approx(15 * np.log(0.75) + 5 * np.log(0.25))
    assert found["log_likelihood_null"] == pytest.approx(20 * np.log(0.5))
    assert (found["n_tasks"], found["willingness_to_pay"]) == (20, None)
    clustered = choice_analysis(data, brand)["part_worths"]  # one answer each: the sandwich, on 19 degrees of freedom
    assert clustered["std_error"].iloc[0] == pytest.approx(worth["std_error"].iloc[0] * np.sqrt(20 / 19))
    assert clustered["ci_high"].iloc[0] == pytest.approx(
        np.log(3) / 2 + stats.t.ppf(0.975, 19) * clustered["std_error"].iloc[0]
    )


def test_the_part_worths_and_standard_errors_against_an_independent_fit(pilot):
    """Fit statsmodels' conditional logit on the same coded rows."""
    found = choice_analysis(pilot, PRODUCT, respondent=None)
    x, _, tasks = _rows(pilot, _model(PRODUCT), ["respondent", "set"])
    other = ConditionalLogit(pilot["choice"], x, groups=tasks).fit(method="newton", tol=1e-12, disp=0)
    assert found["coefficients"].to_numpy() == pytest.approx(np.asarray(other.params), abs=1e-8)
    assert found["covariance"].to_numpy() == pytest.approx(np.asarray(other.cov_params()), abs=1e-8)
    assert found["log_likelihood"] == pytest.approx(other.llf)
    assert list(found["coefficients"].index) == ["brand[a]", "brand[b]", "pack[small]", "price"]


def test_every_level_has_a_part_worth(pilot):
    found = choice_analysis(pilot, PRODUCT)
    worth, beta, covariance = found["part_worths"], found["coefficients"], found["covariance"]
    assert list(worth.index) == [
        ("brand", "a"),
        ("brand", "b"),
        ("brand", "c"),
        ("pack", "small"),
        ("pack", "large"),
        ("price", "per unit"),
    ]
    assert worth.loc["brand", "part_worth"].sum() == pytest.approx(0)
    assert worth.loc[("brand", "c"), "part_worth"] == pytest.approx(-beta["brand[a]"] - beta["brand[b]"])
    last = covariance.loc[["brand[a]", "brand[b]"], ["brand[a]", "brand[b]"]].to_numpy().sum()
    assert worth.loc[("brand", "c"), "std_error"] == pytest.approx(np.sqrt(last))
    assert worth.loc[("price", "per unit"), "part_worth"] == beta["price"]
    assert worth.loc[("price", "per unit"), "std_error"] == pytest.approx(np.sqrt(covariance.loc["price", "price"]))
    quantile = stats.t.ppf(0.975, 29)
    assert (worth["ci_high"] - worth["ci_low"]).to_numpy() == pytest.approx(
        2 * quantile * worth["std_error"].to_numpy()
    )
    narrow = choice_analysis(pilot, PRODUCT, conflevel=0.8)["part_worths"]
    assert ((narrow["ci_high"] - narrow["ci_low"]) < (worth["ci_high"] - worth["ci_low"])).all()


def test_the_willingness_to_pay_and_its_interval_by_their_definitions(pilot):
    found = choice_analysis(pilot, PRODUCT, price="price")
    wtp, beta, covariance = found["willingness_to_pay"], found["coefficients"], found["covariance"].to_numpy()
    assert list(wtp.index) == [("brand", "b"), ("brand", "c"), ("pack", "large")]
    changes = np.array([[-1, 1, 0, 0], [-2, -1, 0, 0], [0, 0, -2, 0.0]])  # each level less its attribute's first
    assert wtp["estimate"].to_numpy() == pytest.approx(-(changes @ beta.to_numpy()) / beta["price"])
    assert (wtp["ci_low"] < wtp["estimate"]).all()
    assert (wtp["estimate"] < wtp["ci_high"]).all()
    quantile = stats.t.ppf(0.975, 29)
    for change, (_, row) in zip(changes, wtp.iterrows(), strict=True):
        for limit in (row["ci_low"], row["ci_high"]):  # at a limit the data just refuse that ratio
            contrast = change + limit * np.array([0, 0, 0, 1.0])
            assert (contrast @ beta.to_numpy()) ** 2 == pytest.approx(quantile**2 * contrast @ covariance @ contrast)


def test_the_willingness_to_pay_for_a_continuous_attribute(pilot):
    """Per unit of it. The pack is given as a size: 1 for small and 2 for large."""
    data = pilot.assign(pack=pilot["pack"].map({"small": 1.0, "large": 2.0}))
    attributes = [PRODUCT[0], Factor(name="pack", low=1.0, high=2.0), PRODUCT[2]]
    found = choice_analysis(data, attributes, price="price")
    beta = found["coefficients"]
    assert found["willingness_to_pay"].loc[("pack", "per unit"), "estimate"] == pytest.approx(
        -beta["pack"] / beta["price"]
    )
    by_level = choice_analysis(pilot, PRODUCT, price="price")["willingness_to_pay"]
    assert found["willingness_to_pay"].loc[("pack", "per unit"), "estimate"] == pytest.approx(
        by_level.loc[("pack", "large"), "estimate"]
    )


def test_a_price_the_data_barely_determine_has_no_finite_interval():
    """Six respondents and a price that hardly matters: zero is among the part-worths of price not refused."""
    beta = TRUE.to_numpy() * np.array([1, 1, 1, 0.05])
    design = choice_design(PRODUCT, 8, 3, random_state=3)
    data = simulate(design["sets"], beta, 6, np.random.default_rng(1))
    found = choice_analysis(data, PRODUCT, price="price")
    price = found["part_worths"].loc[("price", "per unit")]
    assert price["ci_low"] < 0 < price["ci_high"]
    wtp = found["willingness_to_pay"]
    assert np.isneginf(wtp["ci_low"]).all()
    assert np.isposinf(wtp["ci_high"]).all()
    assert np.isfinite(wtp["estimate"]).all()


def test_the_order_of_the_rows_and_the_names_of_the_columns_do_not_matter(pilot):
    found = choice_analysis(pilot, PRODUCT, price="price")
    renamed = pilot.sample(frac=1, random_state=0).rename(columns={"choice": "picked", "respondent": "who", "set": "q"})
    again = choice_analysis(renamed, PRODUCT, choice="picked", task=["who", "q"], respondent="who", price="price")
    pd.testing.assert_frame_equal(found["part_worths"], again["part_worths"], check_exact=False, atol=1e-10)
    pd.testing.assert_frame_equal(
        found["willingness_to_pay"], again["willingness_to_pay"], check_exact=False, atol=1e-8
    )
    one_column = pilot.assign(task=pilot["respondent"] * 100 + pilot["set"])
    alone = choice_analysis(one_column, PRODUCT, task="task")
    pd.testing.assert_frame_equal(found["part_worths"], alone["part_worths"], check_exact=False, atol=1e-10)


def test_a_price_in_the_thousands_is_fitted_as_well(pilot):
    """The same answers with the price in other units: its part-worth scales, the others do not move."""
    found = choice_analysis(pilot, PRODUCT, price="price")
    attributes = [*PRODUCT[:2], Factor(name="price", low=20_000.0, high=40_000.0)]
    scaled = choice_analysis(pilot.assign(price=pilot["price"] * 10_000), attributes, price="price")
    assert scaled["coefficients"]["price"] == pytest.approx(found["coefficients"]["price"] / 10_000, rel=1e-8)
    assert scaled["coefficients"].iloc[:3].to_numpy() == pytest.approx(found["coefficients"].iloc[:3].to_numpy())
    assert scaled["willingness_to_pay"].to_numpy() == pytest.approx(
        found["willingness_to_pay"].to_numpy() * 10_000, rel=1e-6
    )
    assert scaled["part_worths"]["std_error"].iloc[:5].to_numpy() == pytest.approx(
        found["part_worths"]["std_error"].iloc[:5].to_numpy()
    )


def test_a_pilot_study_gives_the_prior_of_the_main_study(pilot, monkeypatch):
    """The whole sequence: fit the pilot, design the main study on its estimates, fit both together."""
    monkeypatch.setattr("process_improve.sensory.choice._STARTS_BAYES", 3)
    first = choice_analysis(pilot, PRODUCT)
    main = choice_design(
        PRODUCT, 8, 3, prior_mean=first["coefficients"], prior_covariance=first["covariance"], random_state=5
    )
    assert main["prior_mean"].equals(first["coefficients"].rename("prior_mean"))
    neutral = choice_design(PRODUCT, 8, 3, random_state=3)
    assert choice_d_error(main["sets"], PRODUCT, TRUE) < choice_d_error(neutral["sets"], PRODUCT, TRUE)
    answers = simulate(main["sets"], TRUE.to_numpy(), 60, np.random.default_rng(6))
    answers["respondent"] += 30
    both = choice_analysis(pd.concat([pilot, answers], ignore_index=True), PRODUCT, price="price")
    assert both["n_tasks"] == 90 * 8
    assert (both["coefficients"] - TRUE).abs().max() < 0.15
    assert (both["part_worths"]["std_error"] < first["part_worths"]["std_error"]).all()


@pytest.mark.slow
def test_the_intervals_hold_the_part_worths_and_the_willingness_to_pay_as_often_as_they_say():
    """Four hundred studies of 20 respondents whose part-worths differ: 95% intervals, clustered on the respondent.

    Three thousand studies gave 0.953 for the part-worths and 0.961 for the willingness to pay,
    whose interval is a little wide with few respondents. Four hundred have a standard error of 0.01.
    """
    design = choice_design(PRODUCT, 8, 3, prior_mean=TRUE, random_state=1)
    rng = np.random.default_rng(12)
    large = simulate(design["sets"], TRUE.to_numpy(), 20_000, rng, spread=0.5)
    target = choice_analysis(large, PRODUCT, respondent=None, price="price")  # what the pooled fit settles on
    held = np.zeros(3)
    n = 400
    for _ in range(n):
        data = simulate(design["sets"], TRUE.to_numpy(), 20, rng, spread=0.5)
        found = choice_analysis(data, PRODUCT, price="price")
        model = choice_analysis(data, PRODUCT, respondent=None)["part_worths"]
        for which, frame, truth in (
            (0, found["part_worths"], target["part_worths"]["part_worth"]),
            (1, found["willingness_to_pay"], target["willingness_to_pay"]["estimate"]),
            (2, model, target["part_worths"]["part_worth"]),
        ):
            held[which] += ((frame["ci_low"] <= truth) & (frame["ci_high"] >= truth)).mean()
    assert held[:2] / n == pytest.approx([0.953, 0.961], abs=0.025)
    assert held[2] / n < 0.93  # the model's own intervals are too narrow when respondents differ


@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        ({"choice": 2}, ValueError, "Each value of 'choice' must be 0 or 1"),
        ({"choice": 0}, ValueError, "240 of the 240 tasks do not show two or more profiles with one picked"),
        ({"brand": "z"}, ValueError, r"Attribute 'brand' has values that are not among its levels .*: \['z'\]"),
        ({"price": np.nan}, ValueError, "The continuous attribute 'price' must be a finite number on every row"),
        (
            {"pack": "small"},
            np.linalg.LinAlgError,
            r"the data do not determine every coefficient.*Attribute 'pack' is shown at one level only.*leave it out",
        ),
    ],
)
def test_answers_that_cannot_be_fitted_are_refused(pilot, change, error, match):
    with pytest.raises(error, match=match):
        choice_analysis(pilot.assign(**change), PRODUCT)


def answered(tasks: list[list[tuple[str, float]]]) -> pd.DataFrame:
    """Return thirty respondents' picks, in turn, from tasks of (brand, price) profiles."""
    rows = [
        {
            "respondent": who,
            "set": number,
            "brand": brand,
            "price": price,
            "choice": int(j == (who + number) % len(task)),
        }
        for who in range(30)
        for number, task in enumerate(tasks)
        for j, (brand, price) in enumerate(task)
    ]
    return pd.DataFrame(rows)


#: tasks that determine a brand and a price, and changes of them that leave something undetermined
_TASKS = [[("a", 1), ("b", 2)], [("b", 1), ("c", 3)], [("c", 2), ("d", 1)], [("d", 2), ("a", 3)]]
_UNDETERMINED = {
    "a level never shown": (
        [[("d" if b == "b" else b, p) for b, p in task] for task in _TASKS],
        {},
        r"^The information matrix is singular: .* The levels \['b'\] of attribute 'brand' are never shown: leave",
    ),
    "a price that never differs within a task": (
        [[(b, float(number)) for b, _ in task] for number, task in enumerate(_TASKS)],
        {},
        r"coefficient\. Attribute 'price' never differs within a task: leave it out of the attributes\.$",
    ),
    "brands in two groups": (
        [[("a", 1), ("b", 2)], [("a", 2), ("b", 1)], [("c", 1), ("d", 2)], [("c", 3), ("d", 1)]],
        {},
        r"coefficient\. The levels \['a', 'b', 'c', 'd'\] of attribute 'brand' fall into groups, and no task shows",
    ),
    "a price that follows the brand": (
        [[(b, float("abcd".index(b))) for b, _ in task] for task in _TASKS],
        {},
        r"coefficient\. The part-worths of \['brand', 'price'\] cannot be told apart.*leave one of them out\.$",
    ),
    "a price that is one with none of these": (
        [[(b, 2.0) for b, _ in task] for task in _TASKS],
        {"opt_out": True},
        r"coefficient\. The part-worths of \['price', 'opt_out'\] cannot be told apart",
    ),
    "an interaction whose products never differ": (
        [[("a", 0), ("b", 0)], [("b", 0), ("c", 0)], [("c", 0), ("d", 0)], [("d", 0), ("d", 1)]],
        {"interactions": [("brand", "price")]},
        r"coefficient\. The part-worths of .*'brand:price'.* cannot be told apart.*An interaction is left out before",
    ),
}


@pytest.mark.parametrize("case", _UNDETERMINED)
def test_part_worths_the_answers_do_not_determine_are_named(case):
    """The refusal names the attribute, and the level, from each of the three fits of a choice experiment (#1991)."""
    tasks, model, match = _UNDETERMINED[case]
    attributes = [
        {"name": "brand", "type": "categorical", "levels": ["a", "b", "c", "d"]},
        {"name": "price", "low": 1.0, "high": 3.0},
    ]
    if case != "a level never shown":
        fitted = choice_analysis(answered(_TASKS), attributes)  # the tasks before the change are fitted
        assert fitted["n_tasks"] == 120
    fits = [choice_analysis, choice_mixed_logit]
    if not model:  # the latent classes take neither
        fits.append(functools.partial(choice_latent_class, n_classes=2))
    for fit in fits:
        with pytest.raises(np.linalg.LinAlgError, match=match):
            fit(answered(tasks), attributes, **model)


def test_a_level_never_shown_is_named_by_a_fit_that_can_do_without_it(pilot):
    """Following the message works: without the level, the same answers are fitted."""
    wider = [Factor(name="brand", type="categorical", levels=["a", "b", "c", "withdrawn"]), *PRODUCT[1:]]
    with pytest.raises(np.linalg.LinAlgError, match=r"\['withdrawn'\] of attribute 'brand' are never shown"):
        choice_analysis(pilot, wider)
    without = choice_analysis(pilot, PRODUCT)
    assert np.isfinite(without["coefficients"]).all()


def test_a_failure_of_the_arithmetic_is_not_blamed_on_an_attribute(pilot, monkeypatch):
    """Answers that determine every part-worth and a solve that fails all the same: the error stays as it was."""
    failed = mock.Mock(side_effect=np.linalg.LinAlgError("Singular matrix"))
    monkeypatch.setattr("process_improve.sensory.choice.fit_conditional_logit", failed)
    with pytest.raises(np.linalg.LinAlgError, match=r"^Singular matrix$"):
        choice_analysis(pilot, PRODUCT)


def test_the_arguments_of_the_analysis_are_checked(pilot):
    with pytest.raises(ValueError, match=r"data has no column \['picked'\]"):
        choice_analysis(pilot, PRODUCT, choice="picked")
    with pytest.raises(ValueError, match=r"data has no column \['price'\]"):
        choice_analysis(pilot.drop(columns="price"), PRODUCT)
    with pytest.raises(ValueError, match="price must be one of the continuous attributes, not 'brand'"):
        choice_analysis(pilot, PRODUCT, price="brand")
    with pytest.raises(ValueError, match="more respondents than the 4 values fitted, and there are 1"):
        choice_analysis(pilot.assign(who=1), PRODUCT, respondent="who")
    with pytest.raises(ValueError, match="more respondents than the 4 values fitted, and there are 4"):
        choice_analysis(pilot[pilot["respondent"] < 4], PRODUCT)
    with pytest.raises(ValueError, match="'price' is the only attribute"):
        choice_analysis(pilot, PRODUCT[2:], price="price")
    with pytest.raises(ValueError, match=r"data must have rows, each with a value in \['respondent', 'set'\]"):
        choice_analysis(pilot.iloc[:0], PRODUCT)
    with pytest.raises(ValueError, match="data must have rows, each with a value in"):
        choice_analysis(pilot.assign(set=pilot["set"].where(pilot["set"] > 1)), PRODUCT)
    with pytest.raises(ValueError, match="conflevel"):
        choice_analysis(pilot, PRODUCT, conflevel=1.0)
    alone = pilot[pilot["respondent"] == 0]
    with pytest.raises(ValueError, match="1 of the 1 tasks do not show two or more profiles with one picked"):
        choice_analysis(alone.iloc[:1], PRODUCT, respondent=None)


def test_part_worths_with_no_finite_estimate_are_refused(pilot):
    """Every respondent picks the cheapest profile of every set: the part-worth of price falls without limit."""
    cheapest = pilot.groupby(["respondent", "set"])["price"].transform("min")
    first = ~pilot.assign(low=pilot["price"] == cheapest).duplicated(["respondent", "set", "low"])
    data = pilot.assign(choice=((pilot["price"] == cheapest) & first).astype(int))
    with pytest.raises(NoFiniteEstimateError, match="The part-worths have no finite estimate: some weighting"):
        choice_analysis(data, PRODUCT)


# --------------------------------------------------------------------------- interactions and "none of these" (#1649)
def simulate_model(sets: pd.DataFrame, model, beta: np.ndarray, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Return every respondent's pick from every set; no profile picked when "none of these" has the top utility."""
    x = _rows(sets, model, "set")[0]
    per_set = int(sets.groupby("set").size().iloc[0])
    utility = (beta[: x.shape[1]] @ x.T + rng.gumbel(size=(n, len(x)))).reshape(n, -1, per_set)
    if model.opt_out:  # the last part-worth is the constant of "none of these"
        none = beta[-1] + rng.gumbel(size=(*utility.shape[:2], 1))
        utility = np.concatenate([utility, none], axis=2)
    picked = (utility == utility.max(axis=2, keepdims=True))[..., :per_set].astype(int)
    data = pd.concat([sets] * n, ignore_index=True)
    return data.assign(respondent=np.repeat(np.arange(n), len(x)), choice=picked.ravel())


@pytest.mark.parametrize(("beta", "d_error"), [(np.zeros(10), 0.306), (np.r_[BETA_1, np.zeros(4)], 0.630)])
def test_the_published_d_error_with_an_interaction_from_the_argument(beta, d_error):
    """The products the published design was coded with by hand, made by ``interactions``."""
    found = choice_d_error(published(INTERACTION), ABC, beta, interactions=[("B", "A")])
    assert round(found, 3) == d_error
    names = _model(ABC, [("A", "B")]).parameters
    assert names[6:] == ["A[1]:B[1]", "A[1]:B[2]", "A[2]:B[1]", "A[2]:B[2]"]


@pytest.mark.slow
def test_a_design_with_an_interaction_estimates_it():
    design = choice_design(ABC, 9, 3, interactions=[("A", "B")], random_state=1)
    assert len(design["parameters"]) == 10
    assert design["d_error"] == pytest.approx(choice_d_error(design["sets"], ABC, interactions=[("A", "B")]))
    assert design["d_error"] < 0.31  # the published design of the same size has 0.306
    assert choice_d_error(design["sets"], ABC) < design["d_error"]  # fewer part-worths, each known better


@pytest.mark.slow
def test_an_interaction_is_recovered_and_reported():
    pairs = [("brand", "pack")]
    model = _model(PRODUCT, pairs)
    truth = np.r_[TRUE.to_numpy(), 0.4, -0.3]  # brand[a]:pack[small], brand[b]:pack[small]
    design = choice_design(PRODUCT, 12, 3, interactions=pairs, random_state=5)
    data = simulate_model(design["sets"], model, truth, 3000, np.random.default_rng(6))
    found = choice_analysis(data, PRODUCT, interactions=pairs)
    estimate, error = found["coefficients"].to_numpy(), np.sqrt(np.diag(found["covariance"]))
    assert np.abs(estimate - truth).max() < 4 * error.max()
    worth = found["part_worths"].loc["brand:pack", "part_worth"]
    assert list(worth.index) == ["a:small", "a:large", "b:small", "b:large", "c:small", "c:large"]
    assert worth.sum() == pytest.approx(0, abs=1e-12)  # effects coding: the cells add to zero across each level
    with pytest.raises(ValueError, match="Every attribute but 'price' is in an interaction"):
        choice_analysis(data, PRODUCT, interactions=pairs, price="price")


def test_none_of_these_has_a_closed_form():
    """Half the tasks show "ours" beside none, 15 of 20 picked; half "theirs", 10 of 20: b - c = log 3, -b - c = 0."""
    data = pd.DataFrame(
        {
            "respondent": np.arange(40),
            "set": np.repeat([1, 2], 20),
            "brand": np.repeat(["ours", "theirs"], 20),
            "choice": [1] * 15 + [0] * 5 + [1] * 10 + [0] * 10,
        }
    )
    brand = [{"name": "brand", "type": "categorical", "levels": ["ours", "theirs"]}]
    found = choice_analysis(data, brand, respondent=None, opt_out=True)
    assert found["coefficients"].to_numpy() == pytest.approx([np.log(3) / 2, -np.log(3) / 2], abs=1e-8)
    assert found["part_worths"].loc[("opt_out", "none of these"), "part_worth"] == pytest.approx(-np.log(3) / 2)
    assert found["log_likelihood_null"] == pytest.approx(40 * np.log(0.5))


@pytest.mark.slow
def test_none_of_these_in_the_design():
    design = choice_design(PRODUCT, 8, 3, opt_out=True, random_state=2)
    assert design["parameters"][-1] == "opt_out"
    chance = design["probabilities"].groupby(design["sets"]["set"]).sum() + design["opt_out_probabilities"]
    assert chance.to_numpy() == pytest.approx(1.0)
    assert design["opt_out_probabilities"].to_numpy() == pytest.approx(0.25)  # utility-neutral: one of four alike
    assert design["d_error"] == pytest.approx(choice_d_error(design["sets"], PRODUCT, opt_out=True))
    # Three profiles and none: three contrasts a set, so two sets determine five part-worths.
    assert choice_design(PRODUCT, 2, 3, opt_out=True, random_state=2)["d_error"] < np.inf
    # One profile and none is a choice too: one contrast a set, so five sets.
    single = choice_design(PRODUCT, 5, 1, opt_out=True, random_state=2)
    assert len(single["sets"]) == 5
    assert single["d_error"] == pytest.approx(choice_d_error(single["sets"], PRODUCT, opt_out=True))


@pytest.mark.slow
def test_the_constant_of_none_of_these_is_recovered():
    model = _model(PRODUCT, opt_out=True)
    truth = np.r_[TRUE.to_numpy(), -2.0]  # none against an average profile at a price of zero
    design = choice_design(PRODUCT, 8, 3, prior_mean=truth, opt_out=True, random_state=7)
    data = simulate_model(design["sets"], model, truth, 2000, np.random.default_rng(8))
    assert 0 < (data.groupby(["respondent", "set"])["choice"].sum() == 0).mean() < 0.5  # some answers are "none"
    found = choice_analysis(data, PRODUCT, opt_out=True, price="price")
    estimate, error = found["coefficients"].to_numpy(), np.sqrt(np.diag(found["covariance"]))
    assert np.abs(estimate - truth).max() < 4 * error.max()
    assert found["willingness_to_pay"] is not None


@pytest.mark.parametrize(
    ("keywords", "match"),
    [
        ({"interactions": [("brand", "brand")]}, "Each interaction must be a pair of two different attributes"),
        ({"interactions": [("brand", "colour")]}, "Each interaction must be a pair of two different attributes"),
        ({"interactions": ["brand"]}, "Each interaction must be a pair of two different attributes"),
        (
            {"interactions": [("brand", "pack"), ("pack", "brand")]},
            r"The interaction \('pack', 'brand'\) is given twice",
        ),
        ({"interactions": [("brand", "price")], "price": "price"}, "'price' is in an interaction"),
    ],
)
def test_interactions_that_cannot_be_used_are_refused(pilot, keywords, match):
    with pytest.raises(ValueError, match=match):
        choice_analysis(pilot, PRODUCT, **keywords)


def test_answers_with_none_of_these_are_checked(pilot):
    with pytest.raises(ValueError, match="do not show one or more profiles with at most one picked"):
        choice_analysis(pilot.assign(choice=1), PRODUCT, opt_out=True)
    with pytest.raises(ValueError, match="do not show two or more profiles with one picked"):
        choice_analysis(pilot.assign(choice=0), PRODUCT)  # without the option, a task with no pick is refused
    with pytest.raises(ValueError, match="An attribute named 'opt_out' would be taken for \"none of these\""):
        _model([{"name": "opt_out", "low": 0.0, "high": 1.0}], opt_out=True)
    with pytest.raises(ValueError, match="no attribute's name may hold ':'"):
        _model([{"name": "a:b", "low": 0.0, "high": 1.0}, *ABC], [("A", "B")])
