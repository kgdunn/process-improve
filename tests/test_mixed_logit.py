"""The mixed logit model: part-worths that differ between respondents (#1649, item 1)."""

from __future__ import annotations

import doctest

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments.factor import Factor
from process_improve.sensory import NoFiniteEstimateError, choice_analysis, choice_design, choice_mixed_logit
from process_improve.sensory import mixed_logit as module
from process_improve.sensory.choice import _contrasts, _model, _rows

PRODUCT = [
    Factor(name="brand", type="categorical", levels=["a", "b", "c"]),
    Factor(name="pack", type="categorical", levels=["small", "large"]),
    Factor(name="price", low=2.0, high=4.0, levels=[2.0, 3.0, 4.0]),
]
MEAN = np.array([0.9, -0.3, -0.4, -0.8])
SPREAD = np.array([0.8, 0.8, 0.5, 0.4])


def simulate(sets: pd.DataFrame, n: int, rng: np.random.Generator, spread: np.ndarray = SPREAD):
    """Return every respondent's pick from every set, and each respondent's own part-worths."""
    x = _rows(sets, _model(PRODUCT), "set")[0]
    per_set = int(sets.groupby("set").size().iloc[0])
    own = MEAN + spread * rng.standard_normal((n, len(MEAN)))
    utility = (own @ x.T + rng.gumbel(size=(n, len(x)))).reshape(n, -1, per_set)
    picked = (utility == utility.max(axis=2, keepdims=True)).astype(int)
    data = pd.concat([sets] * n, ignore_index=True)
    return data.assign(respondent=np.repeat(np.arange(n), len(x)), choice=picked.ravel()), own


@pytest.fixture(scope="module")
def sets() -> pd.DataFrame:
    """Eight sets of three."""
    return choice_design(PRODUCT, 8, 3, random_state=3)["sets"]


@pytest.fixture(scope="module")
def study() -> tuple[pd.DataFrame, np.ndarray, dict]:
    """150 respondents, each answering ten sets of three, with tastes that differ."""
    data, own = simulate(choice_design(PRODUCT, 10, 3, random_state=3)["sets"], 150, np.random.default_rng(7))
    found = choice_mixed_logit(data, PRODUCT, n_draws=300, random_state=1)
    return data, own, found


@pytest.mark.slow
def test_the_population_mean_is_not_attenuated(study) -> None:
    """The pooled fit shrinks the part-worths towards 0; the mixed logit fit holds them."""
    data, _, found = study
    coefficients = found["coefficients"]
    assert np.all(np.abs(coefficients["mean"] - MEAN) < 3 * coefficients["std_error"])
    assert np.all(np.abs(coefficients["spread"] - SPREAD) < 3 * coefficients["spread_std_error"])
    pooled = choice_analysis(data, PRODUCT)["coefficients"].to_numpy()
    assert abs(pooled[0]) < 0.8 * abs(coefficients["mean"].iloc[0])


@pytest.mark.slow
def test_each_respondents_part_worths_are_recovered(study) -> None:
    """The estimates follow the true part-worths, and the intervals hold them as often as they say."""
    _, own, found = study
    contrasts, _ = _contrasts(_model(PRODUCT))
    truth = own @ contrasts.T  # respondent by level, the order of the results' rows

    def by_level(column: str) -> np.ndarray:
        return found["respondents"][column].to_numpy().reshape(truth.shape)

    inside = (by_level("ci_low") <= truth) & (truth <= by_level("ci_high"))
    # the intervals take the estimated means and spreads as true: with 150 respondents they hold
    # about 0.91 to 0.94 of the part-worths, and 0.94 with 400 and 1000 draws
    assert 0.89 <= inside.mean() <= 0.98
    for estimate, true in zip(by_level("part_worth").T, truth.T, strict=True):
        assert np.corrcoef(estimate, true)[0, 1] > 0.5


@pytest.mark.slow
def test_the_layout_of_the_results(study) -> None:
    _, _, found = study
    assert found["part_worths"].index.tolist() == [
        ("brand", "a"),
        ("brand", "b"),
        ("brand", "c"),
        ("pack", "small"),
        ("pack", "large"),
        ("price", "per unit"),
    ]
    levels = found["part_worths"]
    assert levels.loc[("brand", "c"), "part_worth"] == pytest.approx(
        -levels.loc[[("brand", "a"), ("brand", "b")], "part_worth"].sum()
    )
    covariance = found["covariance"]
    assert covariance.index.tolist() == covariance.columns.tolist() == found["coefficients"].index.tolist()
    assert np.diag(covariance) == pytest.approx(found["coefficients"]["std_error"] ** 2)
    assert levels.loc[("pack", "small"), "spread"] == pytest.approx(levels.loc[("pack", "large"), "spread"])
    assert found["respondents"].index.names == ["respondent", "attribute", "level"]
    assert len(found["respondents"]) == 150 * 6
    assert found["effective_draws"].between(1, 300).all()
    assert (found["n_respondents"], found["n_tasks"], found["n_draws"]) == (150, 1500, 300)
    assert found["log_likelihood"] > found["log_likelihood_pooled"]


def test_the_gradient_by_differences(sets: pd.DataFrame) -> None:
    data, _ = simulate(sets, 20, np.random.default_rng(1))
    x, groups, _ = _rows(data, _model(PRODUCT), ("respondent", "set"))
    rows = np.concatenate(groups)
    starts = np.r_[0, np.cumsum([len(g) for g in groups])[:-1]]
    owners = data["respondent"].to_numpy()[[g[0] for g in groups]]
    fit = module._Fit(x[rows], starts, data["choice"].to_numpy()[rows] == 1, owners, 50, np.random.default_rng(0))
    theta = np.array([0.5, -0.2, -0.3, -0.6, 0.4, -0.3, 0.2, 0.5])
    gradient = fit.evaluate(theta)[1].sum(axis=0)
    step = 1e-6
    by_differences = [
        (fit.evaluate(theta + h)[0] - fit.evaluate(theta - h)[0]) / (2 * step) for h in step * np.eye(len(theta))
    ]
    assert gradient == pytest.approx(by_differences, rel=1e-6, abs=1e-6)


def test_the_fit_is_reproducible_and_does_not_depend_on_the_order_of_the_rows(sets: pd.DataFrame) -> None:
    data, _ = simulate(sets, 30, np.random.default_rng(2))
    first = choice_mixed_logit(data, PRODUCT, n_draws=100, random_state=5)
    shuffled = data.sample(frac=1, random_state=0)
    again = choice_mixed_logit(shuffled, PRODUCT, n_draws=100, random_state=5)
    pd.testing.assert_frame_equal(first["coefficients"], again["coefficients"], rtol=1e-5)
    other = choice_mixed_logit(data, PRODUCT, n_draws=100, random_state=6)
    assert not np.allclose(first["coefficients"]["mean"], other["coefficients"]["mean"], rtol=1e-8, atol=0)


def test_respondents_who_do_not_differ(sets: pd.DataFrame) -> None:
    """With one set of part-worths for all, the spreads are small and the means are the pooled ones."""
    data, _ = simulate(sets, 60, np.random.default_rng(3), spread=np.zeros(4))
    found = choice_mixed_logit(data, PRODUCT, n_draws=100, random_state=1)
    pooled = choice_analysis(data, PRODUCT)["coefficients"].to_numpy()
    assert found["coefficients"]["spread"].max() < 0.35
    assert found["coefficients"]["mean"].to_numpy() == pytest.approx(pooled, abs=0.1)


def test_few_draws_and_a_fit_that_stops_early_are_reported(sets: pd.DataFrame, monkeypatch) -> None:
    data, _ = simulate(sets, 30, np.random.default_rng(2))
    with pytest.warns(RuntimeWarning, match="effective draws"):
        choice_mixed_logit(data, PRODUCT, n_draws=10, random_state=1)
    monkeypatch.setattr(module, "_GRADIENT_TOLERANCE", -1.0)
    with pytest.warns(RuntimeWarning, match="may not be the maximum"):
        choice_mixed_logit(data, PRODUCT, n_draws=100, random_state=1)


def test_estimates_that_run_off_are_reported() -> None:
    """With all but one respondent answering one task, the likelihood rises without a maximum."""
    rng = np.random.default_rng(0)
    rows = []
    for respondent in range(60):
        for task in range(2 if respondent == 0 else 1):
            price = rng.choice([1.0, 2.0, 3.0], 2)
            best = np.argmax(np.array([0.5, -0.5]) - 0.7 * price + rng.gumbel(size=2))
            rows += [
                {"respondent": respondent, "set": task, "brand": brand, "price": price[j], "choice": int(j == best)}
                for j, brand in enumerate(["ours", "theirs"])
            ]
    attributes = [
        {"name": "brand", "type": "categorical", "levels": ["ours", "theirs"]},
        {"name": "price", "low": 1.0, "high": 3.0},
    ]
    with (
        pytest.warns(RuntimeWarning, match="do not pin down the part-worths"),
        pytest.raises(np.linalg.LinAlgError, match="not curved like a maximum"),
    ):
        choice_mixed_logit(pd.DataFrame(rows), attributes, n_draws=50, random_state=0)


@pytest.mark.parametrize(
    ("change", "arguments", "error", "match"),
    [
        (None, {"n_draws": 5}, ValueError, "at least 10"),
        (None, {"n_draws": True}, TypeError, "whole number"),
        (None, {"n_draws": 100.0}, TypeError, "whole number"),
        (None, {"task": "set"}, TypeError, "sequence of column names"),
        (None, {"task": None}, TypeError, "sequence of column names"),
        (None, {"task": ["set"]}, ValueError, "respondent's column, then the set's"),
        (None, {"conflevel": 1.5}, ValueError, "conflevel"),
        ({"choice": 2}, {}, ValueError, "must be 0 or 1"),
        ({"choice": 1}, {}, ValueError, "one picked"),
    ],
)
def test_arguments_and_answers_that_are_refused(sets: pd.DataFrame, change, arguments, error, match) -> None:
    data, _ = simulate(sets, 12, np.random.default_rng(2))
    if change is not None:
        data = data.assign(**change)
    with pytest.raises(error, match=match):
        choice_mixed_logit(data, PRODUCT, **arguments)


def test_one_task_per_respondent_is_refused(sets: pd.DataFrame) -> None:
    """One answer each cannot tell the spread from the logit's own noise: such fits ran to thousands."""
    data, _ = simulate(sets, 12, np.random.default_rng(2))
    alone = data.assign(respondent=data["respondent"] * 100 + data["set"])
    with pytest.raises(ValueError, match="Every respondent answers one task"):
        choice_mixed_logit(alone, PRODUCT)


def test_a_respondents_column_named_as_the_results_index_is_refused(sets: pd.DataFrame) -> None:
    data, _ = simulate(sets, 12, np.random.default_rng(2))
    with pytest.raises(ValueError, match="may not be named 'level'"):
        choice_mixed_logit(data.rename(columns={"respondent": "level"}), PRODUCT, task=("level", "set"))


def test_too_few_respondents(sets: pd.DataFrame) -> None:
    data, _ = simulate(sets, 8, np.random.default_rng(2))
    with pytest.raises(ValueError, match="8 means and spreads"):
        choice_mixed_logit(data, PRODUCT)


def test_a_level_picked_every_time_it_is_shown(sets: pd.DataFrame) -> None:
    data, _ = simulate(sets, 12, np.random.default_rng(2))
    rows = data.groupby(["respondent", "set"]).cumcount() == 0
    picked = data.assign(
        choice=rows.astype(int), brand=np.where(rows, "a", np.where(data["brand"] == "a", "b", data["brand"]))
    )
    with pytest.raises(NoFiniteEstimateError, match="no finite estimate"):
        choice_mixed_logit(picked, PRODUCT)


def test_the_examples_run() -> None:
    finder = doctest.DocTestFinder()
    runner = doctest.DocTestRunner()
    for test in finder.find(module, globs={}):  # an empty namespace, as a reader's session starts
        runner.run(test)
    assert runner.failures == 0
    assert runner.tries > 0
