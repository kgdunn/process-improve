"""The latent class logit model: segments of respondents with part-worths of their own (#1649)."""

from __future__ import annotations

import doctest
import functools
import warnings
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from scipy import optimize

from process_improve.sensory import choice_analysis, choice_design, choice_latent_class
from process_improve.sensory import latent_class as module
from process_improve.sensory.mixed_logit import _answers
from tests.test_mixed_logit import PRODUCT, simulate

#: Two segments' part-worths: brand[a], brand[b], pack[small], price.
SEGMENTS = np.array([[1.2, -0.2, -0.6, -1.0], [-0.8, 0.9, 0.5, -0.2]])
#: The respondents of each segment: 65% and 35%.
SIZES = (130, 70)


@functools.cache
def _sets() -> pd.DataFrame:
    """Ten sets of three."""
    return choice_design(PRODUCT, 10, 3, random_state=3)["sets"]


def segmented(sizes: tuple[int, ...] = SIZES, seed: int = 11) -> pd.DataFrame:
    """Return the picks of respondents in the segments of ``SEGMENTS``, ``sizes`` of each, from ten sets."""
    sets = _sets()
    rng = np.random.default_rng(seed)
    parts, first = [], 0
    for mean, size in zip(SEGMENTS, sizes, strict=False):
        part, _ = simulate(sets, size, rng, spread=np.zeros(4), mean=mean)
        parts.append(part.assign(respondent=part["respondent"] + first))
        first += size
    return pd.concat(parts, ignore_index=True)


@pytest.fixture(scope="module")
def study() -> tuple[pd.DataFrame, dict]:
    """200 respondents in two segments, fitted with two classes."""
    data = segmented()
    return data, choice_latent_class(data, PRODUCT, 2, random_state=0)


def test_two_segments_are_found(study) -> None:
    """The fractions, the part-worths and each respondent's segment are recovered."""
    _, found = study
    classes = found["classes"]
    assert classes.index.tolist() == [1, 2]
    assert classes["fraction"].to_numpy() == pytest.approx([0.65, 0.35], abs=0.01)
    assert (classes["std_error"] > 0).all()
    estimates = found["coefficients"]["estimate"].to_numpy().reshape(2, 4)
    errors = found["coefficients"]["std_error"].to_numpy().reshape(2, 4)
    assert np.abs(estimates - SEGMENTS).max() < 3 * errors.max()
    segment = np.repeat([1, 2], SIZES)
    assert (found["membership"].idxmax(axis=1).to_numpy() == segment).mean() > 0.95
    assert found["starts_at_best"] >= 1
    assert found["n_classes"] == 2
    assert found["n_respondents"] == sum(SIZES)


def test_the_tables_agree_with_each_other(study) -> None:
    """Membership sums to 1; a respondent's part-worths are the classes' weighted by membership; levels add to 0."""
    _, found = study
    membership = found["membership"]
    assert membership.sum(axis=1).to_numpy() == pytest.approx(1.0)
    by_class = found["part_worths"]["part_worth"].to_numpy().reshape(2, -1)  # class by level, in one order
    own = found["respondents"]["part_worth"].to_numpy().reshape(len(membership), -1)
    assert own == pytest.approx(membership.to_numpy() @ by_class)
    brand = found["part_worths"].xs("brand", level="attribute")["part_worth"].groupby(level="class").sum()
    assert brand.to_numpy() == pytest.approx(0.0, abs=1e-12)
    worths = found["part_worths"]
    assert (worths["ci_low"] < worths["part_worth"]).all()
    assert (worths["part_worth"] < worths["ci_high"]).all()


@pytest.mark.slow
def test_the_bayesian_criterion_chooses_the_number_of_segments(study) -> None:
    """Pooled, two classes and three: the BIC is smallest at two, the number of segments the data have.

    Three classes put a few respondents in a class of their own, so the likelihood is flat there, with a warning,
    and its criteria are still given to compare. Whether its information can be inverted at all depends on rounding:
    the standard errors are NaN, or those of class 3 are vast.
    """
    data, two = study
    pooled = choice_analysis(data, PRODUCT)
    pooled_bic = -2 * pooled["log_likelihood"] + 4 * np.log(sum(SIZES))
    with pytest.warns(RuntimeWarning, match="do not pin down the part-worths of class 3"):
        three = choice_latent_class(data, PRODUCT, 3, random_state=0)
    errors = three["coefficients"]["std_error"]
    assert errors.isna().all() or errors.loc[3].max() > 1000 * errors.loc[1].max()
    assert three["classes"]["fraction"].sum() == pytest.approx(1.0)
    assert two["bic"] < pooled_bic
    assert two["bic"] < three["bic"]
    assert three["log_likelihood"] >= two["log_likelihood"]
    assert two["log_likelihood"] > two["log_likelihood_pooled"]
    assert two["aic"] == pytest.approx(-2 * two["log_likelihood"] + 2 * 9)


def test_the_scores_are_the_gradient_of_the_log_likelihood() -> None:
    """The analytic scores agree with central differences of the log-likelihood, part-worths and fractions alike."""
    data = segmented((8, 6))
    answers = _answers(data, PRODUCT, "choice", ("respondent", "set"), (), opt_out=False)
    fit = module._Fit(answers.x, answers.starts, answers.picked, answers.owners, 3)
    theta = np.random.default_rng(1).normal(0.0, 0.7, 3 * 4 + 2)
    scores = fit.evaluate(theta)[1].sum(axis=0)
    step = 1e-6
    numeric = [
        (fit.evaluate(theta + e)[0] - fit.evaluate(theta - e)[0]) / (2 * step) for e in step * np.eye(len(theta))
    ]
    assert scores == pytest.approx(numeric, rel=1e-5, abs=1e-6)


def test_the_same_seed_gives_the_same_fit_whatever_the_order_of_the_rows() -> None:
    data = segmented((30, 20))
    first = choice_latent_class(data, PRODUCT, 2, random_state=5)
    shuffled = data.sample(frac=1.0, random_state=1)
    again = choice_latent_class(shuffled, PRODUCT, 2, random_state=5)
    assert again["coefficients"]["estimate"].to_numpy() == pytest.approx(
        first["coefficients"]["estimate"].to_numpy(), abs=1e-5
    )
    assert again["membership"].loc[first["membership"].index].to_numpy() == pytest.approx(
        first["membership"].to_numpy(), abs=1e-5
    )


def test_the_classes_are_numbered_by_size_whatever_the_start() -> None:
    """The smaller segment listed first in the data is still class 2."""
    found = choice_latent_class(segmented((30, 60)), PRODUCT, 2, random_state=2)
    assert found["classes"]["fraction"].is_monotonic_decreasing
    assert found["classes"]["fraction"].iloc[0] == pytest.approx(2 / 3, abs=0.05)


@pytest.mark.slow
def test_the_start_with_the_largest_likelihood_is_kept() -> None:
    """Six respondents who always pick brand a: their class's part-worths run off, and that fit is still the best.

    Its likelihood is the largest the starts reach, so it is kept, with a warning; a start that left the six
    in another class, with a smaller likelihood, is not.
    """
    always, _ = simulate(_sets(), 6, np.random.default_rng(102), spread=np.zeros(4), mean=np.array([40.0, -20, 0, 0]))
    data = pd.concat([segmented((60, 40), seed=2), always.assign(respondent=always["respondent"] + 1000)])
    found = []
    minimize = optimize.minimize
    with (
        mock.patch.object(
            module.optimize, "minimize", side_effect=lambda *a, **k: found.append(minimize(*a, **k)) or found[-1]
        ),
        pytest.warns(RuntimeWarning, match="do not pin down the part-worths of"),
    ):
        fit = choice_latent_class(data, PRODUCT, 3, random_state=2)
    largest = max(-result.fun * fit["n_respondents"] for result in found)
    assert fit["log_likelihood"] == pytest.approx(largest, abs=1e-6)
    assert fit["starts_at_best"] >= 1
    assert (fit["membership"][3].iloc[-6:] > 0.9).all()


def _rate_of_one_start(sizes: tuple[int, ...], n_classes: int, n: int, seed: int = 0) -> float:
    """Return the fraction of ``n`` simulated studies whose fit warns that one start reached its likelihood.

    The warning is raised when ``starts_at_best`` is 1, and only then.
    """
    warned = 0
    for study in range(n):
        data = segmented(sizes, seed=1000 * seed + study)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            found = choice_latent_class(data, PRODUCT, n_classes, random_state=study)
        said = sum("Only one of the 10 random starts" in str(each.message) for each in caught)
        assert said == (found["starts_at_best"] == 1)
        warned += said
    return warned / n


@pytest.mark.slow
def test_segments_far_apart_are_found_by_more_than_one_start() -> None:
    """Two segments far apart, 40 respondents, 200 studies: a second start finds the same fit, and nothing is said.

    None of 1,000 such studies (seeds 0 to 4) gave the warning; the bound is the 5 percent it may cost at most.
    """
    assert _rate_of_one_start((25, 15), 2, 200) <= 0.05


@pytest.mark.slow
def test_a_likelihood_that_one_start_reached_is_reported() -> None:
    """Forty respondents of one segment, fitted with three classes: a start often finds what no other does (#1991).

    The warning came in 30 percent of 200 such studies (28 to 35 percent of 40 for seeds 0 to 4), and in 42
    percent of 125 fitted with four classes. In the others two or more starts agree, which is no proof that the
    three classes are there: the information criteria judge that.
    """
    assert _rate_of_one_start((40,), 3, 40) > 0.1


@pytest.mark.slow
def test_a_far_off_value_is_not_taken_for_a_run_off() -> None:
    """A price entered as 100 in one profile not picked sets the price's largest difference, not its typical one."""
    data = segmented((60, 40))
    unpicked = data.index[(data["respondent"] == 0) & (data["set"] == 1) & (data["choice"] == 0)][0]
    data.loc[unpicked, "price"] = 100.0
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*pin down", category=RuntimeWarning)
        found = choice_latent_class(data, PRODUCT, 2, random_state=0)
    assert found["coefficients"]["std_error"].notna().all()


@pytest.mark.parametrize(
    ("arguments", "error", "match"),
    [
        ({"n_classes": 1}, ValueError, "n_classes must be 2 or more"),
        ({"n_classes": 2.5}, TypeError, "n_classes must be a whole number"),
        ({"n_classes": True}, TypeError, "n_classes must be a whole number"),
        ({"n_classes": 2, "conflevel": 1.5}, ValueError, "conflevel"),
        ({"n_classes": 2, "task": "respondent"}, TypeError, "task must be a sequence"),
        ({"n_classes": 2, "task": ("respondent",)}, ValueError, "task must name the respondent's column"),
        ({"n_classes": 2, "random_state": "seed"}, TypeError, "random_state"),
    ],
)
def test_arguments_that_are_refused(arguments: dict, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        choice_latent_class(segmented((10, 10)), PRODUCT, **arguments)


def test_answers_that_are_refused() -> None:
    data = segmented((10, 10))
    with pytest.raises(ValueError, match="may not be named 'class'"):
        choice_latent_class(data.rename(columns={"respondent": "class"}), PRODUCT, 2, task=("class", "set"))
    alone = data.assign(respondent=data["respondent"] * 100 + data["set"])
    with pytest.raises(ValueError, match="Every respondent answers one task"):
        choice_latent_class(alone, PRODUCT, 2)
    few = segmented((5, 4))
    with pytest.raises(ValueError, match="9 part-worths and fractions, and needs more respondents"):
        choice_latent_class(few, PRODUCT, 2)


def test_the_docstrings() -> None:
    assert doctest.testmod(module, raise_on_error=True).failed == 0
