"""Argument and data guards of MBPCA and MBPLS, and the small paths beside them.

The two estimators share their block validation, constructor checks, projection
guards, SPE limits and score-plot guard, with identical messages, so those tests
run once per class. Everything fits a 10-row, two-block set in milliseconds.
"""

from __future__ import annotations

import itertools
import re
import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from scipy.stats import beta

from process_improve.multivariate._limits import spe_calculation
from process_improve.multivariate.methods import (
    MBPCA,
    MBPLS,
    OPLS,
    PLS,
    PLSDA,
    PRM,
    NotEnoughVarianceError,
    SpecificationWarning,
    randomization_test_mbpls,
)

MultiblockModel = MBPCA | MBPLS


def _blocks(seed: int = 0, n: int = 10) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Return two X-blocks, "a" (5 columns) and "b" (3 columns), and a 2-column Y, from 2 latent variables."""
    rng = np.random.default_rng(seed)
    latent = rng.standard_normal((n, 2))
    blocks = {
        "a": pd.DataFrame(
            latent @ rng.standard_normal((2, 5)) + 0.1 * rng.standard_normal((n, 5)),
            columns=[f"a{i}" for i in range(5)],
        ),
        "b": pd.DataFrame(
            latent @ rng.standard_normal((2, 3)) + 0.1 * rng.standard_normal((n, 3)),
            columns=[f"b{i}" for i in range(3)],
        ),
    }
    y = pd.DataFrame(latent @ rng.standard_normal((2, 2)) + 0.1 * rng.standard_normal((n, 2)), columns=["y1", "y2"])
    return blocks, y


def _fit(cls: type[MultiblockModel], blocks: dict, y: pd.DataFrame, **kwargs: object) -> MultiblockModel:
    """Fit either class: MBPCA takes no Y."""
    model = cls(**{"n_components": 2, **kwargs})
    return model.fit(blocks) if cls is MBPCA else model.fit(blocks, y)


@pytest.mark.parametrize("cls", [MBPCA, MBPLS])
@pytest.mark.parametrize(
    ("make_blocks", "error", "message"),
    [
        (lambda _: {}, TypeError, r"^X must be a non-empty dict\[str, pd\.DataFrame\]\.$"),
        (
            lambda blocks: {**blocks, "a": blocks["a"].to_numpy()},
            TypeError,
            r"^X\['a'\] must be a pandas DataFrame; got ndarray\.$",
        ),
        (
            lambda blocks: {**blocks, "b": blocks["b"].iloc[:9]},
            ValueError,
            r"^All X-blocks must have the same row count\. Block 'b' has 9 rows; expected 10\.$",
        ),
    ],
    ids=["no-blocks", "block-not-a-frame", "blocks-of-unequal-height"],
)
def test_fit_refuses_malformed_blocks(
    cls: type[MultiblockModel], make_blocks: Callable[[dict], dict], error: type[Exception], message: str
) -> None:
    """X must be a non-empty dict of DataFrames that all have the same number of rows."""
    blocks, y = _blocks()
    with pytest.raises(error, match=message):
        _fit(cls, make_blocks(blocks), y)


@pytest.mark.parametrize("cls", [MBPCA, MBPLS])
@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"n_components": 0}, r"^n_components must be >= 1; got 0\.$"),
        ({"max_iter": 0}, r"^max_iter must be >= 1; got 0\.$"),
        ({"algorithm": "nipals", "tol": 10.0}, r"^Tolerance should not be too large; got 10\.0\.$"),
        ({"algorithm": "nipals", "tol": 1e-30}, r"^Tolerance must exceed machine precision; got 1e-30\.$"),
        ({"algorithm": "dense", "tol": 10.0}, r"^Tolerance should not be too large; got 10\.0\.$"),
        ({"algorithm": "dense", "tol": 1e-30}, r"^Tolerance must exceed machine precision; got 1e-30\.$"),
    ],
    ids=[
        "no-components",
        "no-iterations",
        "tol-too-large",
        "tol-below-precision",
        "dense-tol-too-large",
        "dense-tol-below-precision",
    ],
)
def test_invalid_settings_are_refused(cls: type[MultiblockModel], arguments: dict, message: str) -> None:
    """Counts must be positive, and the tolerance must sit between machine precision and 10.

    The dense path iterates too, so it checks its tolerance as the masked path does: it used to
    take any, and one above about 1 stopped the loop before its first pass (#1028).
    """
    blocks, y = _blocks()
    with pytest.raises(ValueError, match=message):
        _fit(cls, blocks, y, **arguments)


@pytest.mark.parametrize("cls", [MBPCA, MBPLS])
@pytest.mark.parametrize(
    ("action", "error", "message"),
    [
        (lambda model, blocks: model.diagnose(blocks["a"]), TypeError, r"^X must be a dict\[str, pd\.DataFrame\]\.$"),
        (
            lambda model, blocks: model.diagnose({"a": blocks["a"]}),
            ValueError,
            r"^Missing X-blocks for prediction: \['b'\]\.$",
        ),
        (
            lambda model, blocks: model.diagnose({**blocks, "a": blocks["a"].iloc[:, :4]}),
            ValueError,
            r"^Block 'a' must have 5 columns; got 4\.$",
        ),
        (
            lambda model, blocks: model.spe_contributions(blocks["a"]),
            TypeError,
            r"^X must be a dict\[str, pd\.DataFrame\]\.$",
        ),
        (
            lambda model, blocks: model.spe_contributions({"a": blocks["a"]}),
            ValueError,
            r"^Missing X-blocks: \['b'\]\.$",
        ),
        (
            lambda model, _: model.block_spe_limit("zz"),
            KeyError,
            r"Unknown block 'zz'\. Known blocks: \['a', 'b'\]\.",
        ),
        (
            lambda model, _: model.super_score_plot(pc_horiz=0),
            ValueError,
            r"^pc_horiz and pc_vert must be in 1\.\.2\.$",
        ),
        (
            lambda model, _: model.super_score_plot(pc_vert=3),
            ValueError,
            r"^pc_horiz and pc_vert must be in 1\.\.2\.$",
        ),
    ],
    ids=[
        "diagnose-a-bare-frame",
        "diagnose-a-missing-block",
        "diagnose-a-dropped-column",
        "spe-contributions-of-a-bare-frame",
        "spe-contributions-of-a-missing-block",
        "spe-limit-of-an-unknown-block",
        "score-plot-component-0",
        "score-plot-component-3",
    ],
)
def test_a_fitted_model_refuses_what_it_was_not_fitted_on(
    cls: type[MultiblockModel],
    action: Callable[[MultiblockModel, dict], object],
    error: type[Exception],
    message: str,
) -> None:
    """New data must hold every fitted block at its fitted width, and indices must exist."""
    blocks, y = _blocks()
    model = _fit(cls, blocks, y)
    with pytest.raises(error, match=message):
        action(model, blocks)


@pytest.mark.parametrize(
    ("cls", "method", "component"), [(MBPCA, "super_loadings_bar_plot", 3), (MBPLS, "super_weights_bar_plot", 0)]
)
def test_a_super_bar_plot_refuses_a_component_out_of_range(
    cls: type[MultiblockModel], method: str, component: int
) -> None:
    """The super loading (MBPCA) and super weight (MBPLS) bar plots take a component in 1..A."""
    blocks, y = _blocks()
    with pytest.raises(ValueError, match=r"^component must be in 1\.\.2\.$"):
        getattr(_fit(cls, blocks, y), method)(component)


@pytest.mark.parametrize("cls", [MBPCA, MBPLS])
def test_blocks_given_as_arrays_are_read_with_the_fitted_columns(cls: type[MultiblockModel]) -> None:
    """A block passed as a plain array projects exactly as the same block as a DataFrame."""
    blocks, y = _blocks()
    model = _fit(cls, blocks, y)
    as_arrays = {name: frame.to_numpy() for name, frame in blocks.items()}

    np.testing.assert_allclose(model.diagnose(as_arrays).super_scores, model.diagnose(blocks).super_scores)
    from_arrays, from_frames = model.spe_contributions(as_arrays), model.spe_contributions(blocks)
    for name in blocks:
        np.testing.assert_allclose(from_arrays[name], from_frames[name])
        assert list(from_arrays[name].columns) == list(blocks[name].columns)


@pytest.mark.parametrize("cls", [MBPCA, MBPLS])
def test_spe_limits_follow_the_last_component_spe(cls: type[MultiblockModel]) -> None:
    """Each block's limit is set on its last-component SPE, and the super limit on their root sum of squares."""
    blocks, y = _blocks()
    model = _fit(cls, blocks, y)
    for name in blocks:
        last_spe = model.block_spe_[name].iloc[:, -1].to_numpy()
        assert model.block_spe_limit(name, conf_level=0.95) == pytest.approx(spe_calculation(last_spe, 0.95))
        assert model.block_spe_limit(name, conf_level=0.99) > model.block_spe_limit(name, conf_level=0.95)

    merged = np.sqrt(sum(model.block_spe_[name].iloc[:, -1].to_numpy() ** 2 for name in blocks))
    assert model.super_spe_limit(conf_level=0.95) == pytest.approx(spe_calculation(merged, 0.95))

    # With one block, the merged SPE is that block's SPE, so the two limits agree.
    one_block = _fit(cls, {"a": blocks["a"]}, y)
    assert one_block.super_spe_limit(0.95) == pytest.approx(one_block.block_spe_limit("a", 0.95))


@pytest.mark.parametrize("cls", [MBPCA, MBPLS])
def test_block_t2_is_scaled_as_the_super_t2_is(cls: type[MultiblockModel]) -> None:
    """#513: block and super T² both scale each component by its second moment about zero.

    Scaled that way, one component's T² sums to n - 1 over the n rows that have a score,
    so the last column sums to A (n - 1). The block T² was scaled by the variance about
    the scores' own mean instead. That differs once missing cells leave the scores
    off-center, and a row with no score in the block, which MBPLS allows, made it NaN, so
    every row's T² in that block went unscaled.
    """
    blocks, y = _blocks(n=20)
    gappy = {**blocks, "a": blocks["a"].copy()}
    gappy["a"].iloc[[1, 5, 9], 0] = np.nan
    cases = [gappy]
    if cls is MBPLS:
        no_score = {**gappy, "a": gappy["a"].copy()}
        no_score["a"].iloc[3] = np.nan
        cases.append(no_score)

    for data in cases:
        model = _fit(cls, data, y)
        n_components = model.n_components_
        for name in data:
            t2 = model.block_hotellings_t2_[name].iloc[:, -1]
            assert t2.sum() == pytest.approx(n_components * (t2.notna().sum() - 1)), name
        assert model.super_hotellings_t2_.iloc[:, -1].sum() == pytest.approx(n_components * (len(y) - 1))


@pytest.mark.parametrize("cls", [MBPCA, MBPLS])
def test_a_tolerance_above_1_still_runs_one_pass(cls: type[MultiblockModel]) -> None:
    """The first pass always runs (#1028).

    A centered seed moves by about its own size in the first pass, so a tolerance of 2 is met
    at once: each component is that one pass, as with ``max_iter=1``. The loop used to test the
    tolerance before the first pass, so it never began, and fit raised KeyError for want of a
    block loading.
    """
    blocks, y = _blocks()
    loose = _fit(cls, blocks, y, tol=2.0)
    np.testing.assert_array_equal(loose.fitting_info_["iterations"], [1, 1])
    with pytest.warns(SpecificationWarning, match="did not converge within max_iter=1"):
        one_pass = _fit(cls, blocks, y, max_iter=1)
    np.testing.assert_array_equal(loose.super_scores_, one_pass.super_scores_)
    for name in blocks:
        np.testing.assert_array_equal(loose.block_scores_[name], one_pass.block_scores_[name])


@pytest.mark.parametrize("cls", [MBPCA, MBPLS])
def test_display_results_prints_the_iterations_as_integers(cls: type[MultiblockModel]) -> None:
    """Under numpy 2 the list of iteration counts printed as ``[np.int64(3), ...]``."""
    blocks, y = _blocks()
    lines = _fit(cls, blocks, y).display_results().splitlines()
    assert re.fullmatch(r"  Iterations per PC: \[\d+, \d+\]", lines[-2]), lines[-2]


@pytest.mark.parametrize("cls", [MBPCA, MBPLS])
@pytest.mark.parametrize("show_cumulative", [True, False])
def test_display_results_lines_up_each_value_under_its_header(
    cls: type[MultiblockModel], show_cumulative: bool
) -> None:
    """#1083: each value ends where its header ends, and reads back as the fitted R².

    The headers were as wide as their text and the values nine characters wide, so with a
    block name of any other length the columns drifted away from their headers.
    """
    blocks, y = _blocks()
    blocks = {"a_long_block_name": blocks["a"], "b": blocks["b"]}
    model = _fit(cls, blocks, y)
    lines = model.display_results(show_cumulative=show_cumulative).splitlines()
    header, rule, *rows = lines[1:5]
    assert rule == "  " + "-" * (len(header) - 2)
    right_edges = [[match.end() for match in re.finditer(r"\S+", line)] for line in (header, *rows)]
    assert right_edges[1:] == [right_edges[0]] * len(rows)

    r2x = model.r2_x_per_block_cumulative_ if show_cumulative else model.r2_x_per_block_per_component_
    for component, row in enumerate(rows, start=1):
        cells = dict(zip(header.split(" | "), row.split(" | "), strict=True))
        expected = {"PC": str(component), **{f"R²X[{name}]": f"{r2x.loc[name, component]:.4f}" for name in blocks}}
        if cls is MBPLS:
            r2y = model.r2_y_cumulative_ if show_cumulative else model.r2_y_per_component_
            expected["R²Y"] = f"{r2y.loc[component]:.4f}"
        assert {label.strip(): value.strip() for label, value in cells.items()} == expected
    assert lines[5] == ""


def _assert_same(after: object, before: object) -> None:
    """Assert two diagnose results, or parts of them, equal: frames, series, and dicts of either."""
    if isinstance(before, dict):
        assert isinstance(after, dict)
        assert list(after) == list(before)
        for key, value in before.items():
            _assert_same(after[key], value)
    elif isinstance(before, pd.DataFrame):
        pd.testing.assert_frame_equal(after, before)
    else:
        pd.testing.assert_series_equal(after, before)


@pytest.mark.parametrize("cls", [MBPCA, MBPLS])
@pytest.mark.parametrize("n_components", [1, 3])
def test_a_fitted_model_works_from_its_fitted_components_whatever_n_components_says(
    cls: type[MultiblockModel], n_components: int
) -> None:
    """``set_params(n_components=...)`` without a refit leaves a fitted model as it was (#1028).

    scikit-learn's convention: what a fitted model does depends on its fitted attributes only.
    The projections, the plots, the summary and the contributions read the constructor's
    ``n_components`` instead of ``n_components_``, so on a two-component fit 3 indexed past the
    fitted weights (IndexError), and 1 failed in MBPLS's projection and scored MBPCA's new rows
    on one component.
    """
    blocks, y = _blocks()
    model = _fit(cls, blocks, y)
    result, summary = model.diagnose(blocks), model.display_results()
    contributions = model.score_contributions(blocks, component=2)
    bar_plot = "super_loadings_bar_plot" if cls is MBPCA else "super_weights_bar_plot"

    model.set_params(n_components=n_components)
    _assert_same(dict(model.diagnose(blocks)), dict(result))
    pd.testing.assert_frame_equal(model.transform(blocks), result.super_scores)
    assert model.display_results() == summary
    _assert_same(model.score_contributions(blocks, component=2), contributions)
    assert model.super_score_plot(2, 1).layout.title.text.endswith("PC2 vs PC1")
    assert getattr(model, bar_plot)(2).layout.title.text.endswith("component 2")
    if cls is MBPLS:
        pd.testing.assert_frame_equal(model.predict(blocks), result.predictions)
        risk = randomization_test_mbpls(model, blocks, y, n_permutations=2, random_state=0)
        assert list(risk.index) == [1, 2]


def test_mbpca_with_one_component_reports_its_r2_as_both_increment_and_total() -> None:
    """A one-component MBPCA has the first component of a two-component fit, R2 and all."""
    blocks, _ = _blocks()
    one, two = MBPCA(n_components=1).fit(blocks), MBPCA(n_components=2).fit(blocks)
    pd.testing.assert_frame_equal(one.r2_x_per_block_per_component_, one.r2_x_per_block_cumulative_)
    np.testing.assert_allclose(one.r2_x_per_block_per_component_[1], two.r2_x_per_block_per_component_[1])


def test_mbpca_transform_returns_the_super_scores() -> None:
    """transform() is the Pipeline face of diagnose(): on the training rows it gives the fitted super scores."""
    blocks, _ = _blocks()
    model = MBPCA(n_components=2).fit(blocks)
    scores = model.transform(blocks)
    assert isinstance(scores, pd.DataFrame)
    np.testing.assert_allclose(scores, model.super_scores_, atol=1e-10)


def test_mbpls_accepts_y_as_an_array() -> None:
    """A Y passed as an array fits the same model as the same Y as a DataFrame."""
    blocks, y = _blocks()
    from_frame = MBPLS(n_components=2).fit(blocks, y)
    from_array = MBPLS(n_components=2).fit(blocks, y.to_numpy())
    np.testing.assert_allclose(from_array.predictions_, from_frame.predictions_)


def test_mbpls_refuses_a_y_of_another_height() -> None:
    """Y must have one row per row of the X-blocks, in the words the family uses (#1114)."""
    blocks, y = _blocks()
    message = r"^The X and Y arrays must have the same number of rows: X has 10 and Y has 9\.$"
    with pytest.raises(ValueError, match=message):
        MBPLS(n_components=2).fit(blocks, y.iloc[:9])


@pytest.mark.parametrize("name", ["PLS", "PLSDA", "PRM", "OPLS", "MBPLS-dense", "MBPLS-nipals"])
def test_a_y_uncorrelated_with_every_column_of_x_is_refused_across_the_family(name: str) -> None:
    """Y orthogonal to every column of X leaves no first component, so the fit is refused, as a constant Y is (#1144).

    The columns of a 2^4 design are exactly orthogonal, so three of them have nothing to explain the
    fourth by. PLS, PLSDA, PRM and OPLS raised a ``LinAlgError`` that blamed collinear columns, after
    numpy's warnings of a division by 0; MBPLS fitted every weight 0, and predicted NaN for every new
    row. Unscaled, the same data are refused in the same words.
    """
    design = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=4)), columns=list("abcy"))
    X, y = design[["a", "b", "c"]], design[["y"]] * 2.0 + 5.0
    fits: dict[str, Callable[[], object]] = {
        "PLS": lambda: PLS(n_components=2).fit(X, y),
        "PLSDA": lambda: PLSDA(n_components=2).fit(X, np.where(y["y"] > 5.0, "high", "low")),
        "PRM": lambda: PRM(n_components=2).fit(X, y),
        "OPLS": lambda: OPLS(n_orthogonal_components=1).fit(X, y),
        "MBPLS-dense": lambda: MBPLS(n_components=2).fit({"ab": X[["a", "b"]], "c": X[["c"]]}, y),
        "MBPLS-nipals": lambda: MBPLS(n_components=2, algorithm="nipals").fit({"ab": X[["a", "b"]], "c": X[["c"]]}, y),
    }
    message = r"^There is nothing in X to explain Y by: Y is uncorrelated with every column of X\.$"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(NotEnoughVarianceError, match=message):
            fits[name]()
        if name in ("PLS", "OPLS"):
            unscaled = {"PLS": PLS(n_components=1, scale=False), "OPLS": OPLS(n_orthogonal_components=0, scale=False)}
            with pytest.raises(NotEnoughVarianceError, match=message):
                unscaled[name].fit(X, y - 5.0)


def test_mbpls_select_n_components_takes_a_generator_as_random_state() -> None:
    """A Generator gives the folds its next draw of an int, as PLS.select_n_components takes it (#1128).

    ``RepeatedKFold`` refuses a Generator, and so did this, with a ValueError.
    """
    blocks, y = _blocks(n=20)
    settings = {"max_components": 2, "cv": 4, "n_repeats": 2}
    drawn = int(np.random.default_rng(5).integers(2**31))
    expected = MBPLS.select_n_components(blocks, y, random_state=drawn, **settings).per_fold_rmsecv
    assert not expected.equals(MBPLS.select_n_components(blocks, y, random_state=drawn + 1, **settings).per_fold_rmsecv)
    result = MBPLS.select_n_components(blocks, y, random_state=np.random.default_rng(5), **settings)
    pd.testing.assert_frame_equal(result.per_fold_rmsecv, expected)


def test_mbpls_predictions_plot_defaults_to_the_first_y_and_refuses_an_unknown_one() -> None:
    """Without `variable` the first Y column is drawn; an unknown name lists the known ones."""
    blocks, y = _blocks()
    model = MBPLS(n_components=2).fit(blocks, y)
    fig = model.predictions_vs_observed_plot(y)
    assert isinstance(fig, go.Figure)
    assert fig.layout.title.text == "Predicted vs observed for y1"
    np.testing.assert_allclose(fig.data[0].y, model.predictions_["y1"])

    with pytest.raises(ValueError, match=r"^Unknown Y-variable 'nope'\. Known: \['y1', 'y2'\]\.$"):
        model.predictions_vs_observed_plot(y, variable="nope")


def _t2_by_hand(scores: np.ndarray) -> np.ndarray:
    """Return ``t' S^-1 t`` of each row over the first 1, 2, ... scores, ``S`` their second moments over N - 1."""
    columns = []
    for a in range(1, scores.shape[1] + 1):
        t = scores[:, :a]
        columns.append(np.sum(t @ np.linalg.inv(t.T @ t / (len(t) - 1)) * t, axis=1))
    return np.column_stack(columns)


@pytest.mark.parametrize("cls", [MBPCA, MBPLS])
def test_the_joint_t2_of_a_block_counts_the_correlation_of_its_scores(cls: type[MultiblockModel]) -> None:
    """``block_hotellings_t2_`` adds up squares of correlated scores, so it is not the T2 (MV3-02, #1971)."""
    blocks, y = _blocks(seed=2, n=20)
    blocks["b"].iloc[4] = np.nan
    named = pd.Index([f"row {i}" for i in range(20)])
    model = _fit(cls, {name: X.set_index(named) for name, X in blocks.items()}, y.set_index(named), n_components=3)
    for name, reported in model.block_hotellings_t2_.items():
        joint = model.block_joint_t2(name)
        seen = model.block_scores_[name].notna().all(axis=1).to_numpy()
        assert seen.sum() == (19 if name == "b" else 20)
        assert joint.index.equals(reported.index)
        assert joint.columns.equals(reported.columns)
        assert joint[~seen].isna().all(axis=None)
        by_hand = _t2_by_hand(model.block_scores_[name].to_numpy()[seen])
        np.testing.assert_allclose(joint[seen], by_hand, rtol=1e-7)
        # One score has no other to correlate with; with three the sum differs from the T2 row by row.
        np.testing.assert_allclose(joint[seen].iloc[:, 0], reported[seen].iloc[:, 0], rtol=1e-9)
        assert np.max(np.abs(reported[seen].iloc[:, -1] / by_hand[:, -1] - 1)) > 0.05

    with pytest.raises(KeyError, match=re.escape("Unknown block 'zz'. Known blocks: ['a', 'b'].")):
        model.block_joint_t2("zz")


def test_a_block_score_that_adds_no_direction_adds_nothing_to_the_joint_t2() -> None:
    """A third score that is the sum of the first two, and a fourth of zeros, leave the T2 of two; so do any units."""
    two = np.random.default_rng(3).standard_normal((12, 2))
    scores = np.column_stack([two, two.sum(axis=1), np.zeros(12)])
    expected = _t2_by_hand(two)
    for unit in (1.0, 1e-9, 7e6):
        model = _fit(MBPCA, *_blocks())
        model.block_scores_ = {"a": pd.DataFrame(scores * unit)}
        joint = model.block_joint_t2("a").to_numpy()
        np.testing.assert_allclose(joint, expected[:, [0, 1, 1, 1]], rtol=1e-9)


@pytest.mark.slow
@pytest.mark.parametrize("cls", [MBPCA, MBPLS])
def test_the_joint_t2_of_a_block_holds_the_level_of_the_limit(cls: type[MultiblockModel]) -> None:
    """1% of rows in control lie beyond the 99% limit of a T2; 1.5% do with ``block_hotellings_t2_``.

    Seed 302, 120 models of 60 rows: 3 latent variables, blocks of 6 and 3 variables, 3 components. The limit
    is ((N - 1)^2 / N) Beta(0.99; A/2, (N - A - 1)/2), that of a row the model was fitted to. The rows of one
    model are not independent, so the rates are held to bands.
    """
    rng = np.random.default_rng(302)
    limit = 59**2 / 60 * beta.ppf(0.99, 3 / 2, 56 / 2)
    joint, reported = [], []
    for _ in range(120):
        latent = rng.standard_normal((60, 3))
        blocks = {
            name: pd.DataFrame(latent @ rng.standard_normal((3, width)) + rng.standard_normal((60, width)))
            for name, width in (("a", 6), ("b", 3))
        }
        y = pd.DataFrame(latent @ rng.standard_normal((3, 2)) + 0.5 * rng.standard_normal((60, 2)))
        model = _fit(cls, blocks, y, n_components=3)
        assert model.hotellings_t2_limit(0.99, judged_rows="fitted") == pytest.approx(limit, rel=1e-9)
        for name in blocks:
            joint.append(np.mean(model.block_joint_t2(name).iloc[:, -1] > limit))
            reported.append(np.mean(model.block_hotellings_t2_[name].iloc[:, -1] > limit))
    assert 0.007 < np.mean(joint) < 0.0125
    assert np.mean(reported) > 0.0125
