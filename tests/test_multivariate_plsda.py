"""PLS discriminant analysis (#375).

`PLSDA` is a classification layer over `PLS`, so these tests split into three concerns:
the encoding and decision rules that are new here, the classifier diagnostics, and the
promise that everything `PLS` already offers still works on the subclass.
"""

from __future__ import annotations

import inspect
import itertools
import pathlib
import warnings
from collections.abc import Callable
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.special import softmax
from scipy.stats import norm
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import (
    KFold,
    RepeatedStratifiedKFold,
    ShuffleSplit,
    StratifiedKFold,
    check_cv,
    cross_val_score,
)
from sklearn.pipeline import Pipeline

from process_improve.multivariate._common import FoldsByClass
from process_improve.multivariate._plsda import (
    _bayes_threshold,
    _freedom,
    _gaussian_log_density,
    _indicator_matrix,
    _mean_and_sd,
    _SplitsByLabel,
)
from process_improve.multivariate.methods import (
    PCA,
    PLS,
    PLSDA,
    MCUVScaler,
    NotEnoughVarianceError,
    SpecificationWarning,
    confusion_matrix_plot,
)
from process_improve.visualization.colors import colorscale


def _separable(
    n_per_class: int = 25,
    n_features: int = 6,
    separation: float = 3.0,
    classes: tuple[str, ...] = ("low", "high"),
    seed: int = 0,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Gaussian clusters, one per class, displaced along a random direction.

    ``separation=0`` gives classes that are pure noise, which is what the permutation
    test has to be able to tell from the rest.
    """
    rng = np.random.default_rng(seed)
    directions = rng.standard_normal((len(classes), n_features))
    blocks, labels = [], []
    for position, name in enumerate(classes):
        blocks.append(rng.standard_normal((n_per_class, n_features)) + separation * directions[position])
        labels += [name] * n_per_class
    frame = pd.DataFrame(np.vstack(blocks), columns=[f"x{i}" for i in range(n_features)])
    return frame, np.asarray(labels)


# ---------------------------------------------------------------------------
# Fitting, prediction, and the two decision rules
# ---------------------------------------------------------------------------


def test_plsda_fits_a_binary_problem() -> None:
    """The basic contract: labels in, labels out, with indicator scores in between."""
    X, y = _separable()
    model = PLSDA(n_components=2).fit(X, y)

    assert list(model.classes_) == ["high", "low"]  # np.unique sorts
    assert model.n_classes_ == 2
    assert model.accuracy_ == pytest.approx(1.0)

    predicted = model.predict(X)
    assert predicted.shape == y.shape
    assert set(predicted) <= set(model.classes_)
    assert (predicted == y).all()

    scores = model.decision_function(X)
    assert scores.shape == (len(y), 2)
    assert list(scores.columns) == list(model.classes_)
    # The indicator for the true class is the larger one, by construction of "max".
    assert (scores.to_numpy().argmax(axis=1) == (y == "low").astype(int)).all()


def test_plsda_fits_a_multiclass_problem() -> None:
    """Three classes: one indicator column each, and posteriors that sum to 1."""
    X, y = _separable(classes=("low", "mid", "high"), n_per_class=20, seed=1)
    model = PLSDA(n_components=3).fit(X, y)

    assert model.n_classes_ == 3
    assert model.decision_function(X).shape == (len(y), 3)
    proba = model.predict_proba(X)
    assert proba.shape == (len(y), 3)
    assert proba.sum(axis=1) == pytest.approx(np.ones(len(y)))
    assert (proba >= 0).all()
    # argmax of the posterior recovers the labels on well-separated data.
    assert (model.classes_[proba.argmax(axis=1)] == y).all()


def test_plsda_confusion_and_rates_on_a_held_out_split() -> None:
    """`confusion()` on held-out rows, checked against the counts by hand."""
    X, y = _separable(n_per_class=30, separation=1.2, seed=2)
    train = np.zeros(len(y), dtype=bool)
    train[::2] = True  # every other row, so both classes are in both halves
    model = PLSDA(n_components=2).fit(X[train], y[train])

    held_out = model.confusion(X[~train], y[~train])
    matrix = held_out.matrix.to_numpy()
    assert matrix.sum() == (~train).sum()
    assert list(held_out.matrix.index) == list(model.classes_)
    assert held_out.accuracy == pytest.approx(np.trace(matrix) / matrix.sum())

    # Sensitivity is the diagonal over the row total; specificity is everything else
    # classified as "not this class" over everything that is not this class.
    for position, klass in enumerate(model.classes_):
        actual = matrix[position].sum()
        assert held_out.sensitivity[klass] == pytest.approx(matrix[position, position] / actual)
        negatives = matrix.sum() - actual
        true_negative = matrix.sum() - actual - (matrix[:, position].sum() - matrix[position, position])
        assert held_out.specificity[klass] == pytest.approx(true_negative / negatives)


def test_plsda_confusion_rejects_an_unseen_label() -> None:
    """A label the model never saw is an error, not a silently dropped row."""
    X, y = _separable()
    model = PLSDA(n_components=2).fit(X, y)
    intruder = np.where(np.arange(len(y)) == 0, "unheard-of", y)
    with pytest.raises(ValueError, match=r"labels the model was not fitted on.*unheard-of"):
        model.confusion(X, intruder)


# ---------------------------------------------------------------------------
# The Bayesian decision layer
# ---------------------------------------------------------------------------


def test_bayes_threshold_lands_where_the_densities_cross() -> None:
    """The threshold solves prior_in * N_in(t) == (1 - prior_in) * N_out(t)."""
    # Equal spreads and equal priors: the crossing is the midpoint, exactly.
    assert _bayes_threshold(mean_in=1.0, sd_in=0.2, mean_out=0.0, sd_out=0.2, prior_in=0.5) == pytest.approx(0.5)

    # A more common class gets a lower bar: it takes less evidence to be assigned to it.
    common = _bayes_threshold(mean_in=1.0, sd_in=0.2, mean_out=0.0, sd_out=0.2, prior_in=0.9)
    rare = _bayes_threshold(mean_in=1.0, sd_in=0.2, mean_out=0.0, sd_out=0.2, prior_in=0.1)
    assert common < 0.5 < rare

    # Unequal spreads: check the defining equation directly rather than a closed form.
    mean_in, sd_in, mean_out, sd_out, prior = 1.0, 0.10, 0.0, 0.35, 0.3
    threshold = _bayes_threshold(mean_in, sd_in, mean_out, sd_out, prior)
    assert mean_out < threshold < mean_in

    def density(t: float, mean: float, sd: float) -> float:
        return float(np.exp(-0.5 * ((t - mean) / sd) ** 2) / sd)

    assert prior * density(threshold, mean_in, sd_in) == pytest.approx(
        (1 - prior) * density(threshold, mean_out, sd_out), rel=1e-9
    )

    # A prior so small that neither crossing falls between the means: the midpoint stands in.
    assert _bayes_threshold(mean_in=1.0, sd_in=0.1, mean_out=0.0, sd_out=1.0, prior_in=1e-6) == pytest.approx(0.5)


def _with_a_lone_member(classes: str = "ab") -> tuple[pd.DataFrame, np.ndarray]:
    """Thirty rows of each class of *classes*, and one row of a class ``solo`` six units from them."""
    rng = np.random.default_rng(0)
    centres = 3.0 * np.eye(4)[: len(classes)]
    X = np.vstack([rng.standard_normal((30, 4)) + centre for centre in centres] + [[0.0, 0.0, 0.0, 6.0]])
    return pd.DataFrame(X), np.array([*np.repeat(list(classes), 30), "solo"])


def test_plsda_bayes_rule_reaches_a_class_with_one_member() -> None:
    """A lone member has no spread of its own: the one pooled within the classes stands in for it (#1986).

    With a floor of 1.5e-8 in its place, no row but one of the member's own indicator value could be given its class.
    """
    X, y = _with_a_lone_member()
    model = PLSDA(n_components=3, decision_rule="bayes").fit(X, y)

    column = model.predictions_["solo"].to_numpy()
    squares = sum(np.sum((column[y == klass] - column[y == klass].mean()) ** 2) for klass in "ab")
    assert model.class_statistics_.loc["solo", "sd_in"] == pytest.approx(np.sqrt(squares / (61 - 3)), rel=1e-12)
    # The others keep their own spreads, and the lone member stays in the spread of what is not of their class.
    a = model.predictions_["a"].to_numpy()
    assert model.class_statistics_.loc["a", "sd_in"] == pytest.approx(np.std(a[y == "a"], ddof=1), rel=1e-12)
    assert model.class_statistics_.loc["a", "sd_out"] == pytest.approx(np.std(a[y != "a"], ddof=1), rel=1e-12)

    near = [[0.0, 0.0, 0.0, 6.0], [0.0, 0.0, 0.0, 6.05], [0.1, 0.0, 0.1, 5.9], [0.0, 0.0, 0.0, 7.0]]
    assert model.predict(pd.DataFrame(near)).tolist() == ["solo"] * 4
    assert model.predict(pd.DataFrame(3.0 * np.eye(4)[:2])).tolist() == ["a", "b"]


def test_plsda_with_two_classes_one_of_one_member_is_linear_discriminant_analysis_on_the_indicator() -> None:
    """One class's spread is then both classes' spread, so the rule changes class once, where LDA's does."""
    X, y = _with_a_lone_member("a")
    model = PLSDA(n_components=2, decision_rule="bayes").fit(X, y)
    column = model.predictions_["a"].to_numpy()
    mean_a, mean_solo = column[y == "a"].mean(), column[-1]
    variance = np.sum((column[y == "a"] - mean_a) ** 2) / (31 - 2)

    new = pd.DataFrame(np.linspace([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 6.5], 14))
    values = model.decision_function(new)["a"].to_numpy()
    log_odds = np.log(30) + (values - 0.5 * (mean_a + mean_solo)) * (mean_a - mean_solo) / variance
    np.testing.assert_allclose(model.predict_proba(new)[:, 0], 1.0 / (1.0 + np.exp(-log_odds)), rtol=1e-9)
    assert set(model.predict(new)) == {"a", "solo"}


def test_plsda_of_two_classes_of_one_member_each_has_no_spread_to_pool() -> None:
    """The floor stands in for the spread then, and each row is still given its own class."""
    X = pd.DataFrame([[0.0, 1.0], [1.0, 0.5]])
    model = PLSDA(n_components=1, decision_rule="bayes").fit(X, np.array(["a", "b"]))
    np.testing.assert_allclose(model.class_statistics_[["sd_in", "sd_out"]], _FLOOR)
    assert model.predict(X).tolist() == ["a", "b"]


_DECISION_LAYER = ("class_statistics_", "confusion_matrix_", "accuracy_", "sensitivity_", "specificity_", "priors_")


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("weight", [1.0, 0.25])
def test_plsda_rows_of_weight_0_are_left_out_of_the_decision_layer(n_classes: int, weight: float) -> None:
    """The fit to the rows of one weight is the unweighted fit to those rows alone, its decision rule included.

    Five rows far out in the first class, at weight 0, still set its mean and spread (#1986). A class of which every
    row has weight 0 is no class of the model.
    """
    X, y = _with_a_lone_member("abc"[:n_classes])
    X.iloc[:5] += 40.0
    weights = np.full(len(y), weight)
    weights[:5] = weights[-1] = 0.0
    kept = weights > 0
    weighted = PLSDA(n_components=2, decision_rule="bayes").fit(X, y, sample_weight=weights)
    dropped = PLSDA(n_components=2, decision_rule="bayes").fit(X[kept], y[kept])

    assert weighted.classes_.tolist() == dropped.classes_.tolist() == list("abc"[:n_classes])
    for name in _DECISION_LAYER:
        np.testing.assert_allclose(getattr(weighted, name), getattr(dropped, name), rtol=1e-6, err_msg=name)
    np.testing.assert_array_equal(weighted.predict(X), dropped.predict(X))
    np.testing.assert_allclose(weighted.predict_proba(X), dropped.predict_proba(X), atol=1e-6)


def test_rows_that_count_as_one_by_their_weights_have_a_mean_and_no_spread() -> None:
    """Two rows at weights 1 and 1e-20 are one row in effect: 0 degrees of freedom, its value, and a spread of 0."""
    values, weights = np.array([1.0, 5.0]), np.array([1.0, 1e-20])
    assert _freedom(values, weights) == 0.0
    assert _freedom(values, None) == 1.0
    assert _mean_and_sd(values, weights) == (1.0, 0.0)
    assert _mean_and_sd(values) == (3.0, pytest.approx(np.sqrt(8.0), rel=1e-12))


@pytest.mark.parametrize("classes", ["a", "z", "ab"])
def test_plsda_a_class_left_with_one_row_by_its_weights_is_a_class_of_one_member(classes: str) -> None:
    """Two rows at weights 1 and 1e-12 are one row in effect, with no spread of its own: the pooled one stands in.

    Of two classes the probability is Bayes' rule on those statistics, whether the lone class sorts last
    (``"a"``) or first (``"z"``).
    """
    X, y = _with_a_lone_member(classes)
    X.loc[len(X)] = [9.0, 9.0, 9.0, 9.0]
    y = np.append(y, "solo")
    weights = np.ones(len(y))
    weights[-1] = 1e-12
    model = PLSDA(n_components=2, decision_rule="bayes").fit(X, y, sample_weight=weights)

    column = model.predictions_["solo"].to_numpy()
    squares = sum(np.sum((column[y == klass] - column[y == klass].mean()) ** 2) for klass in classes)
    solo = model.class_statistics_.loc["solo"]
    assert solo.sd_in == pytest.approx(np.sqrt(squares / (29 * len(classes))), rel=1e-9)
    assert solo.mean_in == pytest.approx(column[-2], rel=1e-9)
    if len(classes) == 1:
        first = model.class_statistics_.loc[model.classes_[0]]
        new = pd.DataFrame(np.linspace([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 6.5], 14))
        values = model.decision_function(new)[model.classes_[0]].to_numpy()
        log_odds = np.log(first.prior / (1 - first.prior)) + (
            norm.logpdf(values, first.mean_in, first.sd_in) - norm.logpdf(values, first.mean_out, first.sd_out)
        )
        np.testing.assert_allclose(
            model.predict_proba(new)[:, 0], 1.0 / (1.0 + np.exp(-log_odds)), rtol=1e-8, atol=1e-12
        )


def test_plsda_weights_the_decision_layer_by_hand() -> None:
    """Weighted means and spreads of the indicators, priors by weight, and the same model for the weights times 7."""
    X, labels = _three_classes()
    weights = np.linspace(0.2, 3.0, len(labels))
    model = PLSDA(n_components=2, decision_rule="bayes").fit(X, labels, sample_weight=weights)
    np.testing.assert_allclose(model.priors_, [weights[labels == k].sum() / weights.sum() for k in "abc"])
    for position, klass in enumerate("abc"):
        column = model.predictions_.iloc[:, position].to_numpy()
        for rows, side in ((labels == klass, "in"), (labels != klass, "out")):
            w, values = weights[rows], column[rows]
            mean = np.sum(w * values) / np.sum(w)
            unbiased = np.sum(w * (values - mean) ** 2) / (np.sum(w) - np.sum(w**2) / np.sum(w))
            assert model.class_statistics_.loc[klass, f"mean_{side}"] == pytest.approx(mean, rel=1e-12)
            assert model.class_statistics_.loc[klass, f"sd_{side}"] == pytest.approx(np.sqrt(unbiased), rel=1e-12)
    scaled = PLSDA(n_components=2, decision_rule="bayes").fit(X, labels, sample_weight=7.0 * weights)
    pd.testing.assert_frame_equal(scaled.class_statistics_, model.class_statistics_, rtol=1e-6)


@pytest.mark.parametrize(
    "give",
    [
        np.ndarray.tolist,
        pd.Series,
        lambda counts: counts.reshape(-1, 1),
        lambda counts: counts.astype(np.int8),
        lambda counts: (counts / 7).astype(np.float32),
    ],
    ids=["list", "series", "column", "int8", "float32"],
)
def test_plsda_reads_the_weights_as_floats_however_they_are_held(give: Callable[[np.ndarray], object]) -> None:
    """The same weights give the same model, bit for bit, as a list, a Series, a column or a narrow type.

    The square of a count of 12 does not fit in ``int8``, so the classes' spreads would come out wrong, and the
    priors of ``float32`` weights would hold seven digits.
    """
    X, labels = _three_classes()
    weights = give(np.arange(len(labels)) % 25 + 1)
    model = PLSDA(n_components=2, decision_rule="bayes").fit(X, labels, sample_weight=weights)
    as_floats = np.asarray(weights, dtype=np.float64).ravel()
    reference = PLSDA(n_components=2, decision_rule="bayes").fit(X, labels, sample_weight=as_floats)
    assert model.priors_.dtype == np.float64
    for name in (*_DECISION_LAYER, "predictions_"):
        np.testing.assert_array_equal(getattr(model, name), getattr(reference, name), err_msg=name)
    np.testing.assert_array_equal(model.predict_proba(X), reference.predict_proba(X))


def test_plsda_of_two_weighted_classes_reads_one_weighted_gaussian_each() -> None:
    """Two classes' columns mirror each other: the posterior is Bayes' rule on the first one's weighted statistics."""
    X, y = _separable(n_per_class=12, separation=1.0, classes=("a", "b"), seed=4)
    weights = np.random.default_rng(1).uniform(0.05, 3.0, len(y))
    model = PLSDA(n_components=2, decision_rule="bayes").fit(X, y, sample_weight=weights)
    a = model.class_statistics_.loc["a"]
    values = model.decision_function(X)["a"].to_numpy()
    odds = a.prior * norm.pdf(values, a.mean_in, a.sd_in) / ((1 - a.prior) * norm.pdf(values, a.mean_out, a.sd_out))
    np.testing.assert_allclose(model.predict_proba(X)[:, 0], odds / (1 + odds), rtol=1e-8)


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        (np.ones(3), "sample_weight has 3 entries"),
        (np.r_[-1.0, np.ones(14)], "sample_weight must be non-negative"),
        (np.r_[np.nan, np.ones(14)], "sample_weight must be finite"),
        (np.zeros(15), "at least 2 classes"),
    ],
)
def test_plsda_refuses_the_weights_pls_refuses(weights: np.ndarray, message: str) -> None:
    X, labels = _three_classes()
    with pytest.raises(ValueError, match=message):
        PLSDA(n_components=1).fit(X, labels, sample_weight=weights)


def test_plsda_bayes_rule_recovers_the_rare_class() -> None:
    """The point of the "bayes" rule: "max" cannot see that one class is rare.

    With a 1:9 split the rare class's indicator column is pulled toward zero, because
    nine rows in ten want it there. Argmax then hands almost everything to the common
    class: on the fixture below it misses six of the eight rare samples, for a rare-class
    sensitivity of 0.25, while looking respectable at 92.5% overall accuracy.

    The Bayesian rule reads the column against its in-class and out-of-class spread. Under the
    training frequencies it finds three of the eight; under equal priors, where a rare sample missed
    counts as much as a common one, all eight. It found seven under the training frequencies while the
    likelihood ratio entered twice, which applied the square root of the prior odds, 1:3 for 1:9 (#1986).
    """
    rng = np.random.default_rng(7)
    n_rare, n_common, n_features = 8, 72, 5
    direction = rng.standard_normal(n_features)
    X = pd.DataFrame(
        np.vstack(
            [
                rng.standard_normal((n_rare, n_features)) + 1.1 * direction,
                rng.standard_normal((n_common, n_features)),
            ]
        ),
        columns=[f"x{i}" for i in range(n_features)],
    )
    y = np.array(["rare"] * n_rare + ["common"] * n_common)

    by_max = PLSDA(n_components=2, decision_rule="max").fit(X, y)
    by_bayes = PLSDA(n_components=2, decision_rule="bayes").fit(X, y)
    by_uniform = PLSDA(n_components=2, decision_rule="bayes", priors="uniform").fit(X, y)

    # Both fitted the same PLS model: only the rule differs, so the indicators match.
    np.testing.assert_allclose(by_max.decision_function(X).to_numpy(), by_bayes.decision_function(X).to_numpy())
    # The empirical prior is 1:9, and the Bayesian rule uses it.
    assert by_bayes.priors_ == pytest.approx([n_common / len(y), n_rare / len(y)])
    # The rows Bayes' rule gives the rare class, written out: prior times density, on the rare column.
    column, rare = by_bayes.predictions_["rare"].to_numpy(), y == "rare"
    density = {
        kind: norm.pdf(column, column[rows].mean(), column[rows].std(ddof=1))
        for kind, rows in (("rare", rare), ("common", ~rare))
    }
    for model, prior in ((by_bayes, 0.1), (by_uniform, 0.5)):
        expected = prior * density["rare"] > (1 - prior) * density["common"]
        np.testing.assert_array_equal(model.predict(X) == "rare", expected)
    assert by_max.confusion_matrix_.loc["rare", "rare"] == 2
    assert by_bayes.confusion_matrix_.loc["rare", "rare"] == 3
    assert by_uniform.confusion_matrix_["rare"].to_dict() == {"common": 10, "rare": 8}


def test_plsda_priors_argument() -> None:
    """`priors` accepts the two names and an explicit vector, and rejects nonsense."""
    X, y = _separable(n_per_class=10, classes=("a", "b", "c"), seed=3)
    assert PLSDA(n_components=2, priors="uniform").fit(X, y).priors_ == pytest.approx([1 / 3, 1 / 3, 1 / 3])
    assert PLSDA(n_components=2, priors=[0.2, 0.3, 0.5]).fit(X, y).priors_ == pytest.approx([0.2, 0.3, 0.5])

    with pytest.raises(ValueError, match="priors must be 'empirical', 'uniform', or an array"):
        PLSDA(n_components=2, priors="whatever").fit(X, y)
    with pytest.raises(ValueError, match="priors has 2 entries but there are 3 classes"):
        PLSDA(n_components=2, priors=[0.5, 0.5]).fit(X, y)
    with pytest.raises(ValueError, match="priors must be positive and sum to 1"):
        PLSDA(n_components=2, priors=[0.2, 0.2, 0.2]).fit(X, y)


# ---------------------------------------------------------------------------
# Validation and the permutation test
# ---------------------------------------------------------------------------


def test_plsda_rejects_input_it_cannot_use() -> None:
    """Each rejection names what is wrong with the call."""
    X, y = _separable(n_per_class=10)
    with pytest.raises(ValueError, match=r"decision_rule must be one of"):
        PLSDA(n_components=2, decision_rule="vote").fit(X, y)
    with pytest.raises(ValueError, match=r"at least 2 classes to discriminate"):
        PLSDA(n_components=2).fit(X, np.array(["same"] * len(y)))
    with pytest.raises(ValueError, match=r"X has 20 rows but y has 5 labels"):
        PLSDA(n_components=2).fit(X, y[:5])
    # A missing label, as None or NaN, names no class: it used to fail on a KeyError or on sorting.
    for missing in (None, np.nan):
        gappy = y.astype(object)
        gappy[[3, 17]] = missing
        with pytest.raises(ValueError, match=r"^y has no label in 2 of its rows; every row needs a class\.$"):
            PLSDA(n_components=2).fit(X, gappy)
        with pytest.raises(ValueError, match=r"^y has no label in 2 of its rows; every row needs a class\.$"):
            PLSDA.compare_cv_criteria(X, gappy)
    numbers = np.where(y == "low", 0.0, 1.0)
    numbers[0] = np.nan
    with pytest.raises(ValueError, match=r"^y has no label in 1 of its rows"):
        PLSDA(n_components=2).fit(X, numbers)


@pytest.mark.slow
def test_plsda_permutation_test_tells_signal_from_chance() -> None:
    """Separable data is significant; the same shape of noise is not.

    This is the test the issue asks for, and it is the one PLS-DA most needs: training
    accuracy is 1.0 on both datasets below, so nothing about the fitted model
    distinguishes them. Only the cross-validated null does.
    """
    signal_x, signal_y = _separable(n_per_class=20, n_features=5, separation=3.0, seed=4)
    noise_x, noise_y = _separable(n_per_class=20, n_features=5, separation=0.0, seed=4)

    signal = PLSDA(n_components=2).fit(signal_x, signal_y)
    noise = PLSDA(n_components=2).fit(noise_x, noise_y)

    signal_result = signal.permutation_test(signal_x, signal_y, n_permutations=19, cv=4, random_state=0)
    noise_result = noise.permutation_test(noise_x, noise_y, n_permutations=19, cv=4, random_state=0)

    assert signal_result.p_value <= 0.05
    assert signal_result.observed > noise_result.observed
    assert noise_result.p_value > 0.05
    # The null sits near chance for a two-class problem in both cases; it is the observed
    # value that moves, which is what makes the comparison meaningful.
    assert noise_result.null.mean() == pytest.approx(0.5, abs=0.15)
    assert signal_result.n_permutations + signal_result.n_failed == 19
    # Floor of the p-value with the +1 correction on both sides.
    assert signal_result.p_value >= 1.0 / (1 + signal_result.n_permutations)


@pytest.mark.slow
def test_plsda_permutation_test_is_reproducible() -> None:
    """The same `random_state` gives the same null, a different one does not."""
    X, y = _separable(n_per_class=15, n_features=4, seed=5)
    model = PLSDA(n_components=2).fit(X, y)
    first = model.permutation_test(X, y, n_permutations=9, cv=3, random_state=42)
    again = model.permutation_test(X, y, n_permutations=9, cv=3, random_state=42)
    other = model.permutation_test(X, y, n_permutations=9, cv=3, random_state=7)

    np.testing.assert_allclose(first.null, again.null)
    assert first.p_value == again.p_value
    assert not np.array_equal(first.null, other.null)


def test_plsda_permutation_test_without_cross_validation_is_the_fast_path() -> None:
    """`cv=None` scores on the training data; documented as quick and weak."""
    X, y = _separable(n_per_class=12, n_features=4, seed=6)
    model = PLSDA(n_components=2).fit(X, y)
    result = model.permutation_test(X, y, n_permutations=5, cv=None, random_state=0)
    assert result.observed == pytest.approx(model.accuracy_)
    assert result.null.size == 5
    # A model that memorizes the real labels memorizes shuffled ones too, which is exactly
    # why this path is not the default: the null sits far above chance.
    assert result.null.mean() > 0.5


def _null_fits_that_fail(monkeypatch: pytest.MonkeyPatch, every: int) -> None:
    """Make every `every`-th null fit raise NotEnoughVarianceError, as a collapsed shuffle does.

    Call 0 is the observed fit, which always succeeds; with ``every=1`` every null fit fails.
    """
    original = PLSDA._clone_unfitted
    calls = itertools.count()

    def clone_that_may_not_fit(self: PLSDA) -> PLSDA:
        fresh = original(self)
        call = next(calls)
        if call > 0 and call % every == 0:

            def refuse(*_args: object, **_kwargs: object) -> PLSDA:
                raise NotEnoughVarianceError("simulated: nothing left to fit")

            fresh.fit = refuse  # type: ignore[method-assign]
        return fresh

    monkeypatch.setattr(PLSDA, "_clone_unfitted", clone_that_may_not_fit)


def test_plsda_permutation_test_drops_draws_that_cannot_be_fitted(monkeypatch: pytest.MonkeyPatch) -> None:
    """A shuffle that cannot be fitted is dropped from the null, not scored as zero, and counted."""
    X, y = _separable(n_per_class=12, n_features=4, seed=6)
    model = PLSDA(n_components=2).fit(X, y)
    _null_fits_that_fail(monkeypatch, every=2)
    with pytest.warns(
        SpecificationWarning,
        match=r"^5 of 10 permutations could not be fitted at n_components=2 and were dropped; "
        r"the p-value is over the remaining 5\.",
    ):
        result = model.permutation_test(X, y, n_permutations=10, cv=None, random_state=0)
    assert (result.n_permutations, result.n_failed) == (5, 5)
    assert result.null.size == 5


def test_plsda_permutation_test_refuses_when_no_draw_can_be_fitted(monkeypatch: pytest.MonkeyPatch) -> None:
    """With every shuffle unfittable there is no null to compare against, and the error says what to change."""
    X, y = _separable(n_per_class=12, n_features=4, seed=6)
    model = PLSDA(n_components=2).fit(X, y)
    _null_fits_that_fail(monkeypatch, every=1)
    with pytest.raises(
        RuntimeError,
        match=r"^Every one of the 10 permutations failed to fit at n_components=2\. There is no null distribution "
        r"to compare against; refit with fewer components, or with more samples per fold\.$",
    ):
        model.permutation_test(X, y, n_permutations=10, cv=None, random_state=0)


def test_plsda_score_weights_each_sample() -> None:
    """Weighted accuracy counts each sample by its weight: all on the right ones gives 1, on the wrong ones 0."""
    X, y = _separable(n_per_class=20, separation=1.0, seed=13)
    model = PLSDA(n_components=2).fit(X, y)
    right = model.predict(X) == y
    assert 0 < right.sum() < len(y)  # some of each, so the weights have something to choose

    assert model.score(X, y, sample_weight=np.ones(len(y))) == pytest.approx(model.score(X, y))
    assert model.score(X, y, sample_weight=right.astype(float)) == pytest.approx(1.0)
    assert model.score(X, y, sample_weight=(~right).astype(float)) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# ROC / AUC
# ---------------------------------------------------------------------------


def test_plsda_roc_auc() -> None:
    """AUC comes from the continuous indicator, so the decision rule cannot change it."""
    # Deliberately only partly separable, so the AUC is strictly inside (0.5, 1) and the
    # assertions below are about the number rather than about a saturated 1.0.
    X, y = _separable(n_per_class=25, separation=0.45, seed=8)
    by_max = PLSDA(n_components=2).fit(X, y)
    by_bayes = PLSDA(n_components=2, decision_rule="bayes").fit(X, y)
    auc = by_max.roc_auc(X, y)
    assert 0.5 < auc < 1.0
    assert auc == pytest.approx(by_bayes.roc_auc(X, y))

    # Either class may be named positive and the answer is the same, which is not a
    # coincidence: the one-hot columns sum to 1 in every row, and PLS predictions are
    # affine in the scores, so for two classes the predicted columns sum to exactly 1 as
    # well. One indicator is therefore the exact mirror of the other, and mirroring both
    # the score and the label leaves the ranking, and the AUC, untouched.
    scores = by_max.decision_function(X)
    assert scores.sum(axis=1).to_numpy() == pytest.approx(np.ones(len(y)))
    assert by_max.roc_auc(X, y, positive_class=by_max.classes_[0]) == pytest.approx(
        by_max.roc_auc(X, y, positive_class=by_max.classes_[1])
    )


def test_plsda_roc_auc_needs_a_positive_class_when_multiclass() -> None:
    """With three classes there is no default positive class to assume."""
    X, y = _separable(n_per_class=15, classes=("a", "b", "c"), seed=9)
    model = PLSDA(n_components=2).fit(X, y)
    with pytest.raises(ValueError, match=r"roc_auc needs `positive_class` when there are 3 classes"):
        model.roc_auc(X, y)
    assert 0.5 < model.roc_auc(X, y, positive_class="b") <= 1.0
    with pytest.raises(ValueError, match=r"positive_class 'z' is not one of"):
        model.roc_auc(X, y, positive_class="z")


# ---------------------------------------------------------------------------
# sklearn contract, and everything inherited from PLS
# ---------------------------------------------------------------------------


def test_plsda_satisfies_the_sklearn_classifier_contract() -> None:
    """A classifier, not a regressor, despite inheriting PLS's RegressorMixin."""
    model = PLSDA(n_components=2, decision_rule="bayes", priors="uniform")
    assert is_classifier(model)
    assert not is_regressor(model)

    assert clone(model).get_params()["decision_rule"] == "bayes"
    assert model.set_params(n_components=3).n_components == 3
    assert set(model.get_params()) >= {"n_components", "decision_rule", "priors", "scale", "max_iter"}

    X, y = _separable(n_per_class=20, seed=10)
    pipe = Pipeline([("scale", MCUVScaler()), ("da", PLSDA(n_components=2))])
    scores = cross_val_score(pipe, X, y, cv=StratifiedKFold(4))
    assert scores.shape == (4,)
    assert scores.min() > 0.5  # separable data; anything at chance means the wiring broke
    # cross_val_score with no `scoring=` goes through `score`, which must be accuracy and
    # not the R2 that PLS.score would return for the same call.
    assert pipe.fit(X, y).score(X, y) == pytest.approx(1.0)


def test_plsda_constructor_forwards_every_pls_parameter() -> None:
    """`PLSDA.__init__` must leave nothing `PLS.__init__` owns unset.

    It names the base explicitly (`PLS.__init__(self, ...)`) rather than going through
    `super()`, because `ClassifierMixin` sits in front of `PLS` in the MRO and defines no
    `__init__`, so the two forms are the same call and only the explicit one says which
    constructor runs. The risk that trades for is a parameter added to `PLS` and not
    forwarded here, so this reads the base signature rather than a list that would go
    stale the moment `PLS` grows an argument.
    """

    def unlike(default: object) -> object:
        """Build a value that is definitely not `default`, so a dropped forward cannot hide.

        Comparing against PLS's own defaults would not do: a parameter that PLSDA stops
        forwarding falls back to exactly that default, so the check would pass on the
        bug it exists to catch. `bool` is tested before `int` because it is one.
        """
        if isinstance(default, bool):
            return not default
        if isinstance(default, int):
            return default + 7
        if isinstance(default, float):
            return default * 10.0 + 1.0
        if isinstance(default, str):
            return default + "-changed"
        if default is None:
            return {"md_method": "pmp"}
        raise AssertionError(f"extend `unlike` to cover {type(default).__name__}")

    empty = inspect.Parameter.empty
    asked: dict[str, object] = {
        name: 3 if parameter.default is empty else unlike(parameter.default)
        for name, parameter in inspect.signature(PLS.__init__).parameters.items()
        if name != "self" and parameter.kind is not inspect.Parameter.VAR_KEYWORD
    }
    assert asked, "PLS.__init__ takes no parameters; this test is checking nothing"

    model = PLSDA(**asked)  # a TypeError here means PLSDA no longer accepts one of them
    for name, expected in asked.items():
        assert getattr(model, name, None) == expected, f"PLSDA.__init__ did not forward {name!r} to PLS"


def test_plsda_keeps_every_pls_diagnostic() -> None:
    """The whole point of subclassing: the latent-variable view is still there."""
    X, y = _separable(n_per_class=20, n_features=7, seed=11)
    model = PLSDA(n_components=3).fit(X, y)

    assert isinstance(model, PLS)
    assert model.scores_.shape == (len(y), 3)
    assert model.x_loadings_.shape == (7, 3)
    assert list(model.x_loadings_.index) == list(X.columns)
    assert model.vip().shape == (7,)
    assert np.isfinite(model.hotellings_t2_.to_numpy()).all()
    assert model.spe_limit(0.95) > 0
    assert 0 < float(model.r2_cumulative_.iloc[-1]) <= 1.0

    # The Y-block here is the class indicators, so the explained-variance plot must say
    # "Y-variance" as it does for PLS, not "X-variance" as an exact-name check would give.
    assert "Y-variance" in model.explained_variance_plot().layout.title.text


def test_plsda_pickles_and_keeps_its_decision_layer() -> None:
    """A fitted classifier survives a round trip, decision layer included."""
    import pickle

    X, y = _separable(n_per_class=15, seed=12)
    model = PLSDA(n_components=2, decision_rule="bayes").fit(X, y)
    reloaded = pickle.loads(pickle.dumps(model))  # noqa: S301 - our own object
    np.testing.assert_array_equal(reloaded.predict(X), model.predict(X))
    np.testing.assert_allclose(reloaded.predict_proba(X), model.predict_proba(X))
    pd.testing.assert_frame_equal(reloaded.class_statistics_, model.class_statistics_)


# ---------------------------------------------------------------------------
# Plot and real data
# ---------------------------------------------------------------------------


def test_confusion_matrix_plot() -> None:
    """The heat map carries the counts, or the row fractions when asked."""
    X, y = _separable(n_per_class=20, separation=1.0, seed=13)
    model = PLSDA(n_components=2).fit(X, y)

    fig = model.confusion_matrix_plot()
    assert len(fig.data) == 1
    assert fig.data[0].type == "heatmap"
    np.testing.assert_allclose(np.asarray(fig.data[0].z), model.confusion_matrix_.to_numpy())
    assert fig.layout.yaxis.autorange == "reversed"  # printed top-to-bottom

    normalised = model.confusion_matrix_plot(settings={"normalize": True})
    assert np.asarray(normalised.data[0].z).sum(axis=1) == pytest.approx(np.ones(model.n_classes_))

    with pytest.raises(ValueError, match="Model is not fitted"):
        confusion_matrix_plot(PLSDA(n_components=2))


def test_confusion_matrix_plot_is_drawn_in_a_colour_map_of_the_package_unless_plotly_s_is_named() -> None:
    """Devon by default, light where a cell is empty; another map of the package by its name; else Plotly's own."""
    model = PLSDA(n_components=2).fit(*_separable(n_per_class=20, separation=1.0, seed=13))
    as_stops = lambda scale: [list(stop) for stop in scale]  # noqa: E731
    assert as_stops(model.confusion_matrix_plot().data[0].colorscale) == colorscale("devon")
    lajolla = model.confusion_matrix_plot(settings={"colorscale": "lajolla"}).data[0].colorscale
    assert as_stops(lajolla) == colorscale("lajolla")
    blues = model.confusion_matrix_plot(settings={"colorscale": "Blues"}).data[0].colorscale
    assert blues[0][1] == "rgb(247,251,255)", "Plotly's own Blues, as before"


def test_confusion_matrix_plot_of_a_supplied_matrix() -> None:
    """A matrix passed in, say a held-out one, is drawn as given, onto the figure passed in.

    The model need not be fitted then, and `show_values=False` leaves the cells unlabeled.
    """
    go = pytest.importorskip("plotly.graph_objects")
    held_out = pd.DataFrame([[5, 1], [2, 7]], index=["high", "low"], columns=["high", "low"])
    canvas = go.Figure()
    fig = confusion_matrix_plot(PLSDA(n_components=2), held_out, settings={"show_values": False}, fig=canvas)
    assert fig is canvas
    np.testing.assert_allclose(np.asarray(fig.data[0].z), held_out.to_numpy())
    assert fig.data[0].text is None


@pytest.mark.dataset
def test_plsda_on_the_cheddar_cheese_data() -> None:
    """A real dataset: predict whether a cheese tastes above or below the median.

    Thirty cheeses, three chemical measurements, and a tasting score. Splitting the score
    at its median turns the package's own regression example into the classification
    question a process engineer actually asks: is this batch a good one, and which
    measurement says so.
    """
    folder = pathlib.Path("src/process_improve/datasets/multivariate")
    path = folder / "cheddar-cheese.csv"
    if not path.exists():
        pytest.skip("cheddar-cheese.csv fixture not present")
    data = pd.read_csv(path, index_col=0)
    X = data[["Acetic", "H2S", "Lactic"]]
    y = np.where(data["Taste"] > data["Taste"].median(), "tasty", "bland")

    model = PLSDA(n_components=2).fit(X, y)
    assert list(model.classes_) == ["bland", "tasty"]
    # Real, noisy, correlated data: not perfectly separable, but clearly better than
    # chance, and the AUC says the ranking is sound.
    assert 0.7 < model.accuracy_ < 1.0
    assert model.roc_auc(X, y) > 0.85
    # H2S is the strongest single predictor of taste in this dataset, which the regression
    # write-up also finds; VIP should rank it top.
    assert model.vip().idxmax() == "H2S"


# ---------------------------------------------------------------------------
# Checked by hand: each number against a calculation that does not use PLSDA
# ---------------------------------------------------------------------------

_FLOOR = float(np.sqrt(np.finfo(float).eps))


def _assert_near(actual: object, expected: object, rtol: float = 1e-7) -> None:
    """Assert agreement to ``rtol`` of each value, or of the largest one for a value near 0.

    Two iterative fits, ours and sklearn's, agree to their convergence tolerances; the
    absolute floor is that tolerance scaled to the largest value compared.
    """
    expected = np.asarray(expected, dtype=float)
    finite = np.abs(expected[np.isfinite(expected)])
    floor = rtol * (float(finite.max()) if finite.size else 0.0)
    np.testing.assert_allclose(np.asarray(actual, dtype=float), expected, rtol=rtol, atol=floor)


def _sklearn_indicators(x_train: np.ndarray, labels: np.ndarray, x_new: np.ndarray, n_components: int) -> np.ndarray:
    """Predicted one-hot indicators from sklearn's PLSRegression, autoscaled as PLSDA is, converged tightly."""
    classes = np.unique(labels)
    indicators = (labels[:, None] == classes[None, :]).astype(float)
    model = PLSRegression(n_components=n_components, scale=True, tol=1e-14, max_iter=10_000)
    return model.fit(np.asarray(x_train), indicators).predict(np.asarray(x_new))


def _crossing(mean_in: float, sd_in: float, mean_out: float, sd_out: float, prior: float) -> float:
    """Where prior * N_in(t) == (1 - prior) * N_out(t) between the means, by bracketing; else the midpoint."""
    sd_in, sd_out = max(sd_in, _FLOOR), max(sd_out, _FLOOR)

    def excess(t: float) -> float:
        return np.log(prior) + norm.logpdf(t, mean_in, sd_in) - np.log1p(-prior) - norm.logpdf(t, mean_out, sd_out)

    lo, hi = sorted((mean_in, mean_out))
    if excess(lo) * excess(hi) > 0:  # no crossing between the means
        return 0.5 * (lo + hi)
    return float(brentq(excess, lo, hi, xtol=1e-15, rtol=1e-15, maxiter=500))


def _class_statistics_by_hand(fitted: np.ndarray, labels: np.ndarray, priors: np.ndarray) -> pd.DataFrame:
    """Fit the Gaussians of the decision layer to the in-sample indicators: sample sd."""
    classes = np.unique(labels)
    rows = []
    for position, klass in enumerate(classes):
        inside = labels == klass
        member, other = fitted[inside, position], fitted[~inside, position]
        sd_in = float(np.std(member, ddof=1)) if member.size > 1 else 0.0
        sd_out = float(np.std(other, ddof=1)) if other.size > 1 else 0.0
        rows.append(
            {
                "mean_in": member.mean(),
                "sd_in": max(sd_in, _FLOOR),
                "mean_out": other.mean(),
                "sd_out": max(sd_out, _FLOOR),
                "prior": priors[position],
                "threshold": _crossing(member.mean(), sd_in, other.mean(), sd_out, priors[position]),
            }
        )
    return pd.DataFrame(rows, index=pd.Index(classes, name="class"))


def _log_evidence_by_hand(values: np.ndarray, stats: pd.DataFrame) -> np.ndarray:
    """log(prior) plus the log ratio of the in-class to the out-of-class normal density, per column."""
    return np.column_stack(
        [
            np.log(row.prior)
            + norm.logpdf(values[:, g], row.mean_in, row.sd_in)
            - norm.logpdf(values[:, g], row.mean_out, row.sd_out)
            for g, row in enumerate(stats.itertuples())
        ]
    )


def _confusion_by_hand(truth: np.ndarray, predicted: np.ndarray, classes: np.ndarray) -> pd.DataFrame:
    counts = np.array([[int(np.sum((truth == a) & (predicted == b))) for b in classes] for a in classes])
    return pd.DataFrame(counts, index=pd.Index(classes, name="true"), columns=pd.Index(classes, name="predicted"))


def _three_classes(seed: int = 21) -> tuple[pd.DataFrame, np.ndarray]:
    """Three overlapping classes of 7, 6 and 2 rows, in no sorted order, with rows labeled by name."""
    rng = np.random.default_rng(seed)
    sizes = {"c": 7, "a": 6, "b": 2}
    centres = {"a": [1.0, 0.0, 0.5, 0.0], "b": [0.0, 1.5, 0.0, -0.5], "c": [-1.0, -0.5, 0.0, 0.5]}
    blocks = [rng.standard_normal((n, 4)) + centres[name] for name, n in sizes.items()]
    labels = np.concatenate([[name] * n for name, n in sizes.items()])
    order = rng.permutation(labels.size)
    X = pd.DataFrame(
        np.vstack(blocks)[order], columns=["p", "q", "r", "s"], index=[f"row{i}" for i in range(labels.size)]
    )
    return X, labels[order]


@pytest.mark.parametrize("rule", ["max", "bayes"])
def test_plsda_fit_matches_sklearn_and_the_decision_layer_by_hand(rule: str) -> None:
    """Every fitted number, from sklearn's PLSRegression on the one-hot labels and the formulas written out."""
    X, labels = _three_classes()
    model = PLSDA(n_components=2, decision_rule=rule).fit(X, labels)
    classes = np.array(["a", "b", "c"])
    fitted = _sklearn_indicators(X, labels, X, 2)
    priors = np.array([6, 2, 7]) / 15

    np.testing.assert_array_equal(model.classes_, classes)
    assert model.n_classes_ == 3
    _assert_near(model.priors_, priors, rtol=1e-15)
    # The one-hot block PLS is fitted to: a column per class, named for it, rows as X's.
    assert model.y_loadings_.index.tolist() == ["a", "b", "c"]
    assert model.predictions_.index.equals(X.index)
    assert model.y_scores_.index.equals(X.index)
    _assert_near(model.predictions_, fitted, rtol=1e-6)

    stats = _class_statistics_by_hand(fitted, labels, priors)
    pd.testing.assert_frame_equal(model.class_statistics_, stats, rtol=1e-6)
    pd.testing.assert_series_equal(model.thresholds_, stats["threshold"], rtol=1e-6)
    # Class b has two members: its spread is their sample sd, not the floor of a lone member.
    assert model.class_statistics_.loc["b", "sd_in"] > 100 * _FLOOR

    evidence = _log_evidence_by_hand(fitted, stats)
    by_max, by_bayes = classes[fitted.argmax(axis=1)], classes[evidence.argmax(axis=1)]
    assert (by_max != by_bayes).any()  # the two rules disagree somewhere on this fixture
    predicted = by_max if rule == "max" else by_bayes

    pd.testing.assert_frame_equal(model.confusion_matrix_, _confusion_by_hand(labels, predicted, classes))
    assert model.accuracy_ == pytest.approx((predicted == labels).mean(), abs=1e-15)
    actual = np.array([np.sum(labels == k) for k in classes])
    hits = np.array([np.sum((labels == k) & (predicted == k)) for k in classes])
    false_alarms = np.array([np.sum((labels != k) & (predicted == k)) for k in classes])
    index = pd.Index(classes, name="class")
    pd.testing.assert_series_equal(model.sensitivity_, pd.Series(hits / actual, index=index, name="sensitivity"))
    expected_specificity = (len(labels) - actual - false_alarms) / (len(labels) - actual)
    pd.testing.assert_series_equal(model.specificity_, pd.Series(expected_specificity, index=index, name="specificity"))

    scores = model.decision_function(X)
    pd.testing.assert_index_equal(scores.columns, pd.Index(classes, name="class"))
    assert scores.index.equals(X.index)
    _assert_near(scores, fitted, rtol=1e-6)
    np.testing.assert_array_equal(model.predict(X), predicted)
    _assert_near(model.predict_proba(X), softmax(evidence, axis=1), rtol=1e-5)


def test_plsda_predict_proba_survives_evidence_that_would_overflow() -> None:
    """A row far out along a class gives log evidence past 709, where exp overflows to inf.

    Each row's evidence is shifted by its own largest value before exp, so that row is one-hot,
    and the ordinary row beside it keeps its own posteriors.
    """
    X, y = _separable(n_per_class=12, n_features=3, separation=2.0, seed=31)
    model = PLSDA(n_components=2).fit(X, y)
    far = X.iloc[[0, 1]].copy()
    far.iloc[0] = 60.0 * X.iloc[0]
    stats = _class_statistics_by_hand(_sklearn_indicators(X, y, X, 2), y, np.array([0.5, 0.5]))
    evidence = _log_evidence_by_hand(_sklearn_indicators(X, y, far, 2), stats)
    evidence[:, 1] = np.log(0.5)  # two classes: Bayes' rule on the first column, whose mirror is the second (#1986)
    assert np.abs(evidence[0, 0]) > np.log(np.finfo(float).max)  # its exp is inf or 0
    proba = model.predict_proba(far)
    assert np.isfinite(proba).all()
    _assert_near(proba, softmax(evidence, axis=1), rtol=1e-5)


def test_plsda_predict_proba_survives_evidence_that_would_underflow() -> None:
    """A row far from three classes has log evidence under -745 for each of them, where exp gives 0 for all.

    Each row's evidence is shifted by its own largest value before exp. The far row then keeps the class it is
    least far from, and the ordinary row beside it, whose evidence is hundreds larger, keeps its own posteriors.
    """
    X, y = _three_classes()
    model = PLSDA(n_components=2).fit(X, y)
    far = X.iloc[[0, 1]].copy()
    far.iloc[0] = 40.0 * X.iloc[0]
    stats = _class_statistics_by_hand(_sklearn_indicators(X, y, X, 2), y, np.array([6, 2, 7]) / 15)
    evidence = _log_evidence_by_hand(_sklearn_indicators(X, y, far, 2), stats)
    exp_is_zero_under = np.log(np.finfo(float).smallest_subnormal)
    assert evidence[0].max() < exp_is_zero_under  # unshifted, the far row is 0 / 0
    assert evidence[0].max() - evidence[1].max() < exp_is_zero_under  # as it is shifted by the other row's largest
    proba = model.predict_proba(far)
    assert np.isfinite(proba).all()
    _assert_near(proba, softmax(evidence, axis=1), rtol=1e-5)


def test_gaussian_log_density_and_the_class_spread_by_hand() -> None:
    """The log density drops only the constant 0.5 log(2 pi); one value has a spread of 0."""
    x = np.array([-1.5, 0.25, 4.0])
    _assert_near(_gaussian_log_density(x, 0.75, 1.6), norm.logpdf(x, 0.75, 1.6) + 0.5 * np.log(2 * np.pi), rtol=1e-14)
    assert _mean_and_sd(np.array([2.5])) == (2.5, 0.0)
    assert _mean_and_sd(np.array([1.0, 4.0])) == pytest.approx((2.5, np.sqrt(4.5)), rel=1e-15)
    assert _mean_and_sd(np.array([1.0, 2.0, 6.0])) == pytest.approx((3.0, np.sqrt(7.0)), rel=1e-15)


@pytest.mark.parametrize(
    ("mean_in", "sd_in", "mean_out", "sd_out", "prior"),
    [
        (3.0, 0.2, 1.5, 0.6, 0.3),  # the in-class spread is the smaller: the first root is between
        (3.0, 0.6, 1.5, 0.2, 0.3),  # the larger: the second root is between
        (1.5, 0.3, 3.0, 0.5, 0.7),  # the class sits below the rest
        (-2.0, 0.4, 0.5, 0.25, 0.55),
        (1.0, 0.5, 0.0, 1.0, 0.2),
    ],
)
def test_bayes_threshold_is_the_crossing_of_the_weighted_densities(
    mean_in: float, sd_in: float, mean_out: float, sd_out: float, prior: float
) -> None:
    assert _bayes_threshold(mean_in, sd_in, mean_out, sd_out, prior) == pytest.approx(
        _crossing(mean_in, sd_in, mean_out, sd_out, prior), abs=1e-12
    )


def test_bayes_threshold_at_its_edges() -> None:
    """The midpoint, the linear root and the floor, each checked by hand."""
    # Equal spreads: one root, t = midpoint + sd^2 ln((1 - p) / p) / (m_in - m_out).
    expected = 2.0 + 0.36 * np.log(0.7 / 0.3) / 2.0
    assert _bayes_threshold(3.0, 0.6, 1.0, 0.6, 0.3) == pytest.approx(expected, rel=1e-14)
    # Equal spreads and equal means: nothing separates the classes, so the midpoint, the mean.
    assert _bayes_threshold(2.5, 0.4, 2.5, 0.4, 0.3) == 2.5
    # A prior so small the weighted densities never cross: the midpoint, and no warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _bayes_threshold(3.0, 0.1, 1.0, 1.0, 1e-6) == 2.0
        assert _bayes_threshold(1.0, 0.1, 3.0, 1.0, 1e-6) == 2.0
    # A spread of 0 is read as the floor sqrt(eps), as a lone class member's is.
    assert _bayes_threshold(1.0, 0.0, 0.0, 0.3, 0.4) == _bayes_threshold(1.0, _FLOOR, 0.0, 0.3, 0.4)
    assert _bayes_threshold(1.0, 0.3, 0.0, 0.0, 0.4) == _bayes_threshold(1.0, 0.3, 0.0, _FLOOR, 0.4)


def test_bayes_threshold_takes_the_linear_root_while_the_quadratic_term_is_rounding() -> None:
    """|quad| <= sqrt(eps) * max(|lin|, 1) is read as equal spreads, and the root is -const / lin.

    With spreads equal to 1e-10, lin = 1e4 and quad = -1e-6: the quadratic formula would lose
    1.5e-7 of the crossing to cancellation, the linear root keeps it to 3e-11.
    """
    near_equal = (1.0, 0.01, 0.0, 0.01 * (1 + 1e-10), 0.3)
    assert _bayes_threshold(*near_equal) == pytest.approx(_crossing(*near_equal), abs=1e-9)
    # With lin near 1 and quad = 1.5 sqrt(eps), past the bound, the quadratic root is the crossing
    # to 1e-9; the linear root would be 1.9e-7 away from it.
    past_bound = (3.0, 1.0, 2.0, float(np.sqrt(1 / (2 * (0.5 + 1.5 * _FLOOR)))), 0.4)
    assert _bayes_threshold(*past_bound) == pytest.approx(_crossing(*past_bound), abs=2e-8)
    # At exactly the bound: an sd_out whose quad is 2**-26 to the bit, with |lin| < 1. The rule
    # includes the bound, so the root is -const / lin, which the quadratic formula misses by 1.3e-7.
    sd_out = 0.9999999850988391
    a, b = 1.0 / (2.0 * sd_out**2), 0.5
    assert a - b == 2.0**-26
    lin = 2.0 * (b * 1.5 - a * 1.0)
    const = a * 1.0 - b * 2.25 + np.log(sd_out) + np.log(0.4 / 0.6)
    assert _bayes_threshold(1.5, 1.0, 1.0, sd_out, 0.4) == pytest.approx(-const / lin, rel=1e-15)
    # |lin| of exactly sqrt(eps) still reads as no slope at all, so the midpoint, not -const / lin = 2.7e7.
    assert _bayes_threshold(2.0**-26, 1.0, 0.0, 1.0, 0.4) == 2.0**-27


def test_bayes_threshold_counts_a_crossing_exactly_on_a_mean_as_between() -> None:
    """With sd ratio 2, equal priors and the means sqrt(ln(2) / 2) apart, the crossing is a mean.

    delta squares to ln(2) / 2 to the bit, so the constant term is 0 exactly and one root is 0.
    """
    delta = np.float64(0.5887050112577373)
    assert delta * delta == np.log(2.0) / 2
    assert _bayes_threshold(delta, 0.5, np.float64(0.0), 1.0, 0.5) == 0.0  # at mean_out, the lower mean
    assert _bayes_threshold(np.float64(0.0), 1.0, -delta, 0.5, 0.5) == 0.0  # at mean_in, the upper mean


def test_plsda_scores_and_rates_on_held_out_rows_by_hand() -> None:
    """Weighted accuracy, and the rates of a class absent from the rows and of the only class in them."""
    X, labels = _three_classes()
    model = PLSDA(n_components=2).fit(X, labels)
    predicted = np.array(["a", "b", "c"])[_sklearn_indicators(X, labels, X, 2).argmax(axis=1)]
    weights = np.linspace(0.5, 2.0, len(labels))
    assert model.score(X, labels, sample_weight=weights) == pytest.approx(
        np.sum(weights * (predicted == labels)) / weights.sum(), rel=1e-14
    )

    only_a = labels == "a"
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # 0 / 0 is the NaN of a rate with no rows to count
        held_out = model.confusion(X[only_a], labels[only_a])
    classes = np.array(["a", "b", "c"])
    pd.testing.assert_frame_equal(held_out.matrix, _confusion_by_hand(labels[only_a], predicted[only_a], classes))
    index = pd.Index(classes, name="class")
    a_hits = np.mean(predicted[only_a] == "a")
    pd.testing.assert_series_equal(
        held_out.sensitivity, pd.Series([a_hits, np.nan, np.nan], index=index, name="sensitivity")
    )
    b_kept = np.mean(predicted[only_a] != "b")
    c_kept = np.mean(predicted[only_a] != "c")
    pd.testing.assert_series_equal(
        held_out.specificity, pd.Series([np.nan, b_kept, c_kept], index=index, name="specificity")
    )
    assert held_out.accuracy == pytest.approx(a_hits, abs=1e-15)
    # One row against two labels: refused, not truncated to the one row.
    with pytest.raises(ValueError, match=r"^X has 1 rows but y has 2 labels\.$"):
        model.confusion(X.iloc[:1], labels[:2])


def test_plsda_roc_auc_by_hand() -> None:
    """The AUC is the fraction of (positive, negative) pairs the indicator ranks the right way round."""
    X, y = _separable(n_per_class=15, separation=0.5, seed=17)
    model = PLSDA(n_components=2).fit(X, y)
    column = _sklearn_indicators(X, y, X, 2)[:, 1]  # classes_[1], "low", is the default positive class
    positive, negative = column[y == "low"], column[y == "high"]
    pairs = positive[:, None] - negative[None, :]
    auc = float(np.mean(pairs > 0) + 0.5 * np.mean(pairs == 0))
    assert 0.5 < auc < 1.0
    assert model.roc_auc(X, y) == pytest.approx(auc, abs=1e-15)

    X3, y3 = _separable(n_per_class=10, classes=("a", "b", "c"), seed=9)
    three = PLSDA(n_components=2).fit(X3, y3)
    with pytest.raises(
        ValueError,
        match=r"^roc_auc needs `positive_class` when there are 3 classes: "
        r"the result is one class against all the others\.$",
    ):
        three.roc_auc(X3, y3)


def _cv_accuracy_by_hand(X: np.ndarray, labels: np.ndarray, splits: list, n_components: int) -> float:
    correct = 0
    for train, test in splits:
        indicators = _sklearn_indicators(X[train], labels[train], X[test], n_components)
        correct += int(np.sum(np.unique(labels[train])[indicators.argmax(axis=1)] == labels[test]))
    return correct / len(labels)


@pytest.mark.slow
def test_plsda_permutation_test_at_its_defaults_by_hand() -> None:
    """99 shuffles, 5 stratified folds each: the observed accuracy, the null and the p-value by hand.

    The folds take each class's rows in a shuffled order, from a seed drawn first from ``random_state`` (#1149).
    The accuracies are multiples of 1/16, so some shuffles tie the observed one, and a tie counts against it.
    """
    X, y = _separable(n_per_class=8, n_features=3, separation=0.6, seed=41)
    values = X.to_numpy()
    model = PLSDA(n_components=1).fit(X, y)
    result = model.permutation_test(X, y, random_state=5)

    rng = np.random.default_rng(5)
    folds = StratifiedKFold(5, shuffle=True, random_state=int(rng.integers(2**31)))

    def cv_accuracy(target: np.ndarray) -> float:
        return _cv_accuracy_by_hand(values, target, list(folds.split(values, target)), 1)

    null = np.array([cv_accuracy(rng.permutation(y)) for _ in range(99)])
    observed = cv_accuracy(y)
    assert (null == observed).any()  # ties, which count as at least as good
    assert result.observed == observed
    np.testing.assert_array_equal(result.null, null)
    assert result.p_value == (1 + np.sum(null >= observed)) / 100
    assert (result.n_permutations, result.n_failed) == (99, 0)


def test_plsda_permutation_test_with_its_other_splitters_by_hand() -> None:
    """Three stratified folds (a Python or a NumPy integer), a KFold given as a splitter, an array X, and no cv."""
    X, y = _separable(n_per_class=6, n_features=3, separation=0.8, seed=43)
    values = X.to_numpy()
    model = PLSDA(n_components=1).fit(X, y)

    def by_hand(cv: object, seed: int) -> tuple[float, np.ndarray]:
        rng = np.random.default_rng(seed)
        # An integer's folds are shuffled by class from a seed drawn first; a splitter is used as it is (#1149).
        splitter = cv
        if isinstance(cv, int | np.integer):
            splitter = StratifiedKFold(cv, shuffle=True, random_state=int(rng.integers(2**31)))

        def accuracy(target: np.ndarray) -> float:
            return _cv_accuracy_by_hand(values, target, list(splitter.split(values, target)), 1)

        null = np.array([accuracy(rng.permutation(y)) for _ in range(4)])
        return accuracy(y), null

    for cv in (3, np.int64(3), KFold(3, shuffle=True, random_state=2)):
        observed, null = by_hand(cv, seed=1)
        for data in (X, values):
            result = model.permutation_test(data, y, n_permutations=4, cv=cv, random_state=1)
            assert result.observed == observed
            np.testing.assert_array_equal(result.null, null)

    # cv=None: the training accuracy of a fit to all rows, for the labels and for each shuffle.
    rng = np.random.default_rng(3)

    def training_accuracy(target: np.ndarray) -> float:
        return float(
            np.mean(np.unique(target)[_sklearn_indicators(values, target, values, 1).argmax(axis=1)] == target)
        )

    null = np.array([training_accuracy(rng.permutation(y)) for _ in range(4)])
    result = model.permutation_test(values, y, n_permutations=4, cv=None, random_state=3)
    assert result.observed == training_accuracy(y)
    np.testing.assert_array_equal(result.null, null)


def test_plsda_sklearn_tags_and_defaults_are_a_classifiers_on_pls_settings() -> None:
    """No regressor tags left behind, one output, and every PLS setting defaulting as PLS's does."""
    tags = PLSDA(n_components=2).__sklearn_tags__()
    assert tags.estimator_type == "classifier"
    assert tags.regressor_tags is None
    assert tags.target_tags.multi_output is False
    params = PLSDA(n_components=2).get_params()
    for name, parameter in inspect.signature(PLS.__init__).parameters.items():
        if parameter.default is not inspect.Parameter.empty:
            assert params[name] == parameter.default, name


class TestPLSDACopyIsDeprecated:
    """PLSDA passes copy to PLS, which never used it: one warning, from the caller, only when passed (#1114)."""

    @pytest.mark.parametrize("copy", [True, False])
    def test_passing_copy_warns_once_and_changes_nothing(self, copy: bool) -> None:
        X, labels = _separable()
        X_before, labels_before = X.copy(), labels.copy()
        with pytest.warns(DeprecationWarning, match="^process_improve") as record:
            old = PLSDA(n_components=2, copy=copy).fit(X, labels)
        assert len(record) == 1
        assert str(record[0].message) == (
            "process_improve.multivariate.methods.PLSDA.copy is deprecated since 2.4.0 and will be removed in 3.0; "
            "no replacement. copy has no effect: PLSDA never modifies the X or y it is given, so leave it out."
        )
        assert pathlib.Path(record[0].filename).name not in {"_pls.py", "_plsda.py"}
        pd.testing.assert_frame_equal(X, X_before)
        np.testing.assert_array_equal(labels, labels_before)
        np.testing.assert_array_equal(old.predict(X), PLSDA(n_components=2).fit(X, labels).predict(X))

    def test_leaving_copy_out_warns_nothing_and_clone_keeps_it(self) -> None:
        X, labels = _separable()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            clone(PLSDA(n_components=2)).fit(X, labels)
        assert clone(PLSDA(n_components=2, copy=False)).get_params()["copy"] is False


def test_plsda_refuses_every_question_until_fitted() -> None:
    X, y = _separable(n_per_class=5)
    model = PLSDA(n_components=1)
    for ask in (
        model.decision_function,
        model.predict,
        model.predict_proba,
        lambda rows: model.confusion(rows, y),
        lambda rows: model.roc_auc(rows, y),
        lambda rows: model.permutation_test(rows, y, n_permutations=1),
    ):
        with pytest.raises(NotFittedError, match="This PLSDA instance is not fitted yet"):
            ask(X)


def test_plsda_fits_with_sample_weights_as_pls_does_on_the_indicators() -> None:
    X, labels = _three_classes()
    weights = np.linspace(0.2, 3.0, len(labels))
    indicators = pd.DataFrame((labels[:, None] == np.array(["a", "b", "c"])).astype(float), index=X.index)
    weighted = PLSDA(n_components=2).fit(X, labels, sample_weight=weights)
    reference = PLS(n_components=2).fit(X, indicators, sample_weight=weights)
    _assert_near(weighted.predictions_, reference.predictions_, rtol=1e-9)
    assert not np.allclose(weighted.predictions_, PLSDA(n_components=2).fit(X, labels).predictions_)


def test_plsda_priors_by_hand() -> None:
    """Exact fractions are read as floats; a prior of 0 or below is refused even when they sum to 1."""
    X, y = _separable(n_per_class=10, classes=("a", "b", "c"), seed=3)
    model = PLSDA(n_components=2, priors=[Fraction(1, 6), Fraction(1, 3), Fraction(1, 2)]).fit(X, y)
    assert model.priors_.dtype == np.float64
    np.testing.assert_array_equal(model.priors_, [1 / 6, 1 / 3, 1 / 2])
    with pytest.raises(ValueError, match=r"^priors must be positive and sum to 1; got \[0\.0, 0\.5, 0\.5\]\.$"):
        PLSDA(n_components=2, priors=[0.0, 0.5, 0.5]).fit(X, y)
    with pytest.raises(ValueError, match=r"^priors must be positive and sum to 1; got \[-0\.5, 0\.75, 0\.75\]\.$"):
        PLSDA(n_components=2, priors=[-0.5, 0.75, 0.75]).fit(X, y)


def _indicator_frame(labels: np.ndarray, index: pd.Index) -> pd.DataFrame:
    """Build the one-hot class indicators, a column per sorted class named as text."""
    classes = np.unique(labels)
    return pd.DataFrame(
        (labels[:, None] == classes[None, :]).astype(float), index=index, columns=[str(c) for c in classes]
    )


def _assert_same_splits(got: list, expected: list) -> None:
    assert len(got) == len(expected)
    for (train, test), (train_expected, test_expected) in zip(got, expected, strict=True):
        np.testing.assert_array_equal(train, train_expected)
        np.testing.assert_array_equal(test, test_expected)


def test_plsda_cross_validation_runs_pls_on_the_class_indicators() -> None:
    """PLS's cross-validation methods take PLSDA's labels and run on the one-hot indicators it fits.

    They used to read the labels as the numeric response: text labels could not be read as
    floats, and labels 0 and 1 gave a shape error against the two indicator columns. An integer
    ``cv`` reaches PLS as ``FoldsByClass``, which shuffles each class into the folds on its own
    (#1149).
    """
    X, y = _separable(n_per_class=8, n_features=4, separation=1.0, classes=("a", "b", "c"), seed=51)
    indicators = _indicator_frame(y, X.index)
    settings = {"max_components": 2, "n_permutations": 9, "n_cv_permutations": 0, "random_state": 0}

    got = PLSDA.compare_cv_criteria(X, y, **settings)
    expected = PLS.compare_cv_criteria(X, indicators, cv=FoldsByClass(7), **settings)
    pd.testing.assert_frame_equal(got.table, expected.table)
    pd.testing.assert_frame_equal(got.recommendations, expected.recommendations)
    _assert_same_splits(got.cv_splits, expected.cv_splits)
    assert type(got.global_model) is PLS

    pv = PLSDA.pseudo_validation_set(X, y, n_components=2, random_state=0)
    pd.testing.assert_frame_equal(pv.Y_pv, indicators)
    pd.testing.assert_frame_equal(
        pv.X_pv, PLS.pseudo_validation_set(X, indicators, n_components=2, cv=FoldsByClass(7), random_state=0).X_pv
    )

    selection = {"max_components": 3, "n_repeats": 2, "random_state": 0}
    chosen = PLSDA.select_n_components(X, y, **selection)
    reference = PLS.select_n_components(X, indicators, cv=FoldsByClass(5), **selection)
    assert chosen.n_components == reference.n_components
    pd.testing.assert_frame_equal(chosen.rmsecv, reference.rmsecv)
    pd.testing.assert_series_equal(chosen.selection_distribution, reference.selection_distribution)

    nesting = {"max_components": 2, "n_inner_repeats": 1, "random_state": 2}  # where six inner folds choose otherwise
    pd.testing.assert_series_equal(
        PLSDA.nested_cv(X, y, **nesting).q2y,  # five inner folds, as PLS has by default
        PLS.nested_cv(X, indicators, outer_cv=FoldsByClass(5), inner_cv=FoldsByClass(5), **nesting).q2y,
    )

    resampling = {"random_state": 0, "show_progress": False}
    classifier = PLSDA(n_components=2, decision_rule="bayes", priors="uniform", scale=True)
    resampled = classifier.cross_validate(X, y, cv=3, **resampling)
    expected_resampling = (
        PLS(n_components=2).fit(X, indicators).cross_validate(X, indicators, cv=FoldsByClass(3), **resampling)
    )
    pd.testing.assert_frame_equal(resampled.beta_mean, expected_resampling.beta_mean)
    # A splitter is used as it is given
    given = classifier.cross_validate(X, y, cv=FoldsByClass(3), **resampling)
    pd.testing.assert_frame_equal(given.beta_mean, expected_resampling.beta_mean)
    pd.testing.assert_series_equal(resampled.q_squared, expected_resampling.q_squared)
    # This model's own PLS settings reach the fit: one component, not PLS's two above.
    one = PLSDA(n_components=1).cross_validate(X, y, cv=3, **resampling)
    pd.testing.assert_frame_equal(
        one.beta_mean,
        PLS(n_components=1)
        .fit(X, indicators)
        .cross_validate(X, indicators, cv=FoldsByClass(3), **resampling)
        .beta_mean,
    )
    # Leave-one-out has no folds to stratify, and is PLS's, by default and by name.
    jackknife = PLSDA(n_components=1).cross_validate(X, y, **resampling)
    pd.testing.assert_frame_equal(
        jackknife.beta_mean,
        PLS(n_components=1).fit(X, indicators).cross_validate(X, indicators, **resampling).beta_mean,
    )
    pd.testing.assert_frame_equal(
        PLSDA(n_components=1).cross_validate(X, y, cv="loo", **resampling).beta_mean, jackknife.beta_mean
    )

    with pytest.raises(ValueError, match=r"^X has 24 rows but y has 23 labels\.$"):
        PLSDA.compare_cv_criteria(X, y[:-1], **settings)


@pytest.mark.parametrize("seed", [24, 25, np.random.default_rng(5)])
def test_plsda_shuffles_each_class_into_the_folds_of_an_integer_cv(seed: int | np.random.Generator) -> None:
    """Every training fold holds every class, as StratifiedKFold shuffles them in, with the same seed (#1149).

    The folds of an integer ``cv`` were PLS's shuffled K-fold, whatever the class of a row. On
    these twelve rows of two classes, seeds 24 and 25 gave ``nested_cv`` an inner training fold
    with one class: its indicator matrix was constant, and the fold's fit refused it.
    """
    X, y = _separable(n_per_class=6, n_features=4, separation=1.0, seed=7)
    # The integer the splitter is seeded with: a Generator gives its next draw, as for PLS's folds
    expected_seed = int(np.random.default_rng(5).integers(2**31)) if isinstance(seed, np.random.Generator) else seed
    expected = list(StratifiedKFold(3, shuffle=True, random_state=expected_seed).split(X, y))

    def fresh() -> int | np.random.Generator:
        return np.random.default_rng(5) if isinstance(seed, np.random.Generator) else seed

    compared = PLSDA.compare_cv_criteria(
        X, y, max_components=1, cv=3, n_permutations=9, n_cv_permutations=0, random_state=fresh()
    )
    _assert_same_splits(compared.cv_splits, expected)
    _assert_same_splits(
        PLSDA.pseudo_validation_set(X, y, n_components=1, cv=3, random_state=fresh()).cv_splits, expected
    )
    nested = PLSDA.nested_cv(
        X, y, max_components=2, outer_cv=3, inner_cv=3, n_inner_repeats=1, n_permutations=9, random_state=fresh()
    )
    assert np.isfinite(nested.q2y).all()


def test_plsda_cross_validation_gives_a_splitter_the_labels() -> None:
    """A stratified splitter splits by class; given the indicators it refuses them as multilabel.

    Labels 0 and 1, X as an array: the indicator columns are "0" and "1", rows numbered from 0.
    """
    X, y = _separable(n_per_class=9, n_features=4, separation=1.0, seed=52)
    values, labels = X.to_numpy(), (y == "low").astype(int)
    indicators = _indicator_frame(labels, pd.RangeIndex(len(labels)))
    assert indicators.columns.tolist() == ["0", "1"]
    splitter = StratifiedKFold(3, shuffle=True, random_state=4)
    splits = list(splitter.split(values, labels))
    settings = {"max_components": 2, "n_permutations": 9, "n_cv_permutations": 0, "random_state": 0}

    got = PLSDA.compare_cv_criteria(values, labels, cv=splitter, **settings)
    _assert_same_splits(got.cv_splits, splits)
    pd.testing.assert_frame_equal(got.table, PLS.compare_cv_criteria(values, indicators, cv=splits, **settings).table)

    pv = PLSDA.pseudo_validation_set(values, labels, n_components=1, cv=splitter, random_state=0)
    _assert_same_splits(pv.cv_splits, splits)
    pd.testing.assert_frame_equal(pv.Y_pv, indicators)

    chosen = PLSDA.select_n_components(values, labels, max_components=2, cv=splitter, random_state=0)
    reference = PLS.select_n_components(values, indicators, max_components=2, cv=splits, random_state=0)
    pd.testing.assert_frame_equal(chosen.rmsecv, reference.rmsecv)

    nesting = {"max_components": 2, "inner_cv": 3, "n_inner_repeats": 1, "random_state": 0}
    nested = PLSDA.nested_cv(values, labels, outer_cv=splitter, **nesting)
    # The inner folds, an integer, shuffle each class in on its own (#1149)
    reference_nested = PLS.nested_cv(
        values, indicators, outer_cv=check_cv(splits), **nesting | {"inner_cv": FoldsByClass(3)}
    )
    pd.testing.assert_series_equal(nested.q2y, reference_nested.q2y)


@pytest.mark.slow
def test_plsda_permutation_test_table_of_its_docstring() -> None:
    """The table under ``cv`` in :meth:`PLSDA.permutation_test`: training accuracy cannot tell noise from signal."""
    rows = {}
    for name, separation in (("separable", 3.0), ("noise", 0.0)):
        X, y = _separable(n_per_class=20, n_features=30, separation=separation, seed=1)
        model = PLSDA(n_components=2).fit(X, y)
        folds = model.permutation_test(X, y, n_permutations=49, cv=4, random_state=0)
        training = model.permutation_test(X, y, n_permutations=49, cv=None, random_state=0)
        rows[name] = (training.observed, folds.observed, folds.p_value, training.p_value)
    assert rows["separable"] == pytest.approx((1.0, 1.0, 0.02, 0.02))
    assert rows["noise"] == pytest.approx((1.0, 0.625, 0.2, 0.02))


def test_a_numpy_integer_cv_gives_the_folds_its_python_integer_gives() -> None:
    """``np.int64(5)`` is a number of folds, shuffled as ``5`` is, not scikit-learn's unshuffled KFold (#1149)."""
    X, y = _separable(n_per_class=10, n_features=4, separation=1.5, seed=7)
    target = pd.DataFrame({"t": X.to_numpy() @ [1.0, 0.5, 0.0, 0.0]})
    settings = {"max_components": 2, "random_state": 0}
    for method, args, folds in [
        (PLS.select_n_components, (X, target), "per_fold_rmsecv"),
        (PCA.select_n_components, (X,), "per_fold_press"),
    ]:
        numpy, plain = method(*args, cv=np.int64(4), **settings), method(*args, cv=4, **settings)
        np.testing.assert_array_equal(np.asarray(numpy[folds]), np.asarray(plain[folds]), err_msg=str(method))
    nesting = {"max_components": 2, "inner_cv": np.int64(3), "n_inner_repeats": 1, "random_state": 0}
    pd.testing.assert_series_equal(
        PLS.nested_cv(X, target, outer_cv=np.int64(3), **nesting).q2y,
        PLS.nested_cv(X, target, outer_cv=3, **nesting | {"inner_cv": 3}).q2y,
    )
    pd.testing.assert_series_equal(
        PLSDA.nested_cv(X, y, outer_cv=np.int64(3), **nesting).q2y,
        PLSDA.nested_cv(X, y, outer_cv=3, **nesting | {"inner_cv": 3}).q2y,
    )


class _RecordingSplitter:
    """A splitter that keeps what it is handed, and makes no split."""

    def split(self, X, y=None, groups=None):
        self.handed = (X, y, groups)
        return iter(())

    def get_n_splits(self, X=None, y=None, groups=None):
        self.handed = (X, y, groups)
        return 7


def test_splits_by_label_hands_the_splitter_the_rows_each_row_s_class_and_the_groups() -> None:
    """Both methods pass on all three arguments, the indicator matrix as the class of each row (#1149)."""
    rows = np.arange(8.0).reshape(4, 2)
    indicators = np.array([[0, 0, 1], [1, 0, 0], [0, 0, 1], [0, 1, 0]])  # classes 2, 0, 2 and 1
    groups = np.array([5, 5, 6, 6])
    splitter = _RecordingSplitter()
    by_label = _SplitsByLabel(splitter)

    for ask in (by_label.split, by_label.get_n_splits):
        ask(rows, indicators, groups)
        got_rows, got_classes, got_groups = splitter.handed
        assert got_rows is rows
        np.testing.assert_array_equal(got_classes, [2, 0, 2, 1])
        assert got_groups is groups
        # With no target there is no class to read, and the splitter is handed none.
        ask(rows)
        assert splitter.handed[0] is rows
        assert splitter.handed[1:] == (None, None)
    assert by_label.get_n_splits(rows, indicators, groups) == 7
    assert by_label.get_n_splits() == 7
    assert splitter.handed == (None, None, None)


def test_plsda_nested_cv_gives_a_splitter_as_inner_cv_the_class_of_each_row() -> None:
    """A stratified splitter refused the class-indicator matrix PLS hands it as a multilabel target (#1149)."""
    X, y = _separable(n_per_class=9, n_features=3, separation=1.5, seed=8)
    inner = StratifiedKFold(3, shuffle=True, random_state=4)
    nested = PLSDA.nested_cv(X, y, outer_cv=3, inner_cv=inner, max_components=2, random_state=0)
    assert np.isfinite(nested.q2y).all()
    # Each inner split is the splitter's own split of those rows by their class.
    _, indicators = _indicator_matrix(X, y)
    rows = X.iloc[:18]
    by_label = list(_SplitsByLabel(inner).split(rows, indicators.iloc[:18]))
    for (got_train, got_test), (train, test) in zip(by_label, inner.split(rows, y[:18]), strict=True):
        np.testing.assert_array_equal(got_train, train)
        np.testing.assert_array_equal(got_test, test)
    assert _SplitsByLabel(inner).get_n_splits(rows, indicators.iloc[:18]) == 3
    # A splitter that is not a BaseCrossValidator, such as a repeated one, is given the labels too.
    repeated = RepeatedStratifiedKFold(n_splits=3, n_repeats=2, random_state=4)
    nested = PLSDA.nested_cv(X, y, outer_cv=3, inner_cv=repeated, max_components=2, random_state=0)
    assert np.isfinite(nested.q2y).all()


def test_plsda_permutation_test_scores_the_rows_its_splitter_tests() -> None:
    """The accuracy is over the rows a splitter tests: two repeats test each row twice, a shuffle split some once."""
    X, y = _separable(n_per_class=12, n_features=3, separation=4.0, seed=2)
    model = PLSDA(n_components=1).fit(X, y)
    repeated = RepeatedStratifiedKFold(n_splits=3, n_repeats=2, random_state=0)
    assert model.permutation_test(X, y, n_permutations=9, cv=repeated, random_state=0).observed == 1.0
    shuffle = ShuffleSplit(n_splits=1, test_size=6, random_state=0)
    assert model.permutation_test(X, y, n_permutations=9, cv=shuffle, random_state=0).observed == 1.0


def test_plsda_permutation_test_reads_a_generator_of_splits_once() -> None:
    """Splits given as a generator were used up by the observed accuracy, and every null draw scored nothing."""
    X, y = _separable(n_per_class=12, n_features=3, separation=1.0, seed=3)
    model = PLSDA(n_components=1).fit(X, y)
    folds = StratifiedKFold(3, shuffle=True, random_state=1)
    listed = model.permutation_test(X, y, n_permutations=9, cv=list(folds.split(X, y)), random_state=0)
    generated = model.permutation_test(X, y, n_permutations=9, cv=folds.split(X, y), random_state=0)
    np.testing.assert_array_equal(generated.null, listed.null)
    assert generated.p_value == listed.p_value
    assert (listed.null > 0).any()
