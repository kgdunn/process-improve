"""Every warning a user's call can raise names that call's line (#1079, #1092, #1169).

Each one passes ``stacklevel=user_stacklevel()``, which walks out of process_improve, scikit-learn
and mutmut. A fixed count named a line in the library as soon as a frame came between the call
and the warning: a private helper, scikit-learn's ``_fit_context`` around ``fit``, a subclass's
``fit`` or another model's inner fit, or the trampoline through which mutmut calls each function
it mutates. Every case below calls the library from this file, so the warning's file is this one.
"""

from __future__ import annotations

import contextlib
import itertools
import re
import textwrap
import types
import warnings
from collections.abc import Callable, Iterable
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from process_improve import _warnings, tool_safety, tool_spec
from process_improve._warnings import user_stacklevel
from process_improve.batch import (
    BatchFeatureExtractor,
    BatchPCA,
    BatchPLS,
    BatchScaler,
    DTWAligner,
    determine_scaling,
    f_agemax,
    f_area,
    smooth_trajectories,
)
from process_improve.batch.preprocessing import batch_dtw
from process_improve.chemistry import apply_transform, classify_zero_states
from process_improve.experiments import (
    DesignRegion,
    Factor,
    analyze_experiment,
    analyze_go_ssd,
    analyze_omars,
    augment_design,
    evaluate_design,
    generate_design,
    marginal_means_prediction,
    optimize_responses,
    read_run_sheet,
    variance_dispersion,
    visualize_doe,
)
from process_improve.experiments._tools.evaluate_design import EvaluateDesignInput, evaluate_design_tool
from process_improve.experiments.models import lm
from process_improve.interactions import interaction_terms
from process_improve.monitoring import ControlChart, calculate_cpk
from process_improve.multivariate._projection import operator_for_pattern
from process_improve.multivariate.methods import (
    ASCA,
    CA,
    FAMD,
    FPCA,
    GPA,
    MBPCA,
    MBPLS,
    MCA,
    MFA,
    OPLS,
    PCA,
    PLS,
    PLSDA,
    PRM,
    TPLS,
    AdaptivePLS,
    DataFrameDict,
    NotEnoughVarianceError,
    check_predictive_signal,
    count_discoveries_under_null,
    hotellings_t2_limit,
    randomization_test_mbpls,
)
from process_improve.regression import OLS, robust_regression
from process_improve.sensory import (
    analyze_descriptive,
    boundary_occupancy,
    choice_d_error,
    choice_latent_class,
    choice_mixed_logit,
    detection_rate,
    dunnett_vs_control,
    mixed_assessor_model,
    tukey_hsd,
    validate_descriptive,
)
from process_improve.sensory import designed as _designed
from process_improve.sensory import latent_class as _latent_class
from process_improve.sensory import mixed_logit as _mixed_logit
from process_improve.univariate import ttest_paired
from process_improve.workbench import Recipe, SourceFile, Transform

_RNG = np.random.default_rng(0)
#: Thirty rows of four columns and one response that depends on three of them.
X = pd.DataFrame(_RNG.normal(size=(30, 4)), columns=list("abcd"))
Y = pd.DataFrame({"y": X.to_numpy() @ [1.0, -0.5, 0.3, 0.0] + _RNG.normal(0.0, 0.3, 30)})
#: A response that has nothing to do with X.
NOISE = pd.DataFrame({"y": np.random.default_rng(3).normal(size=30)})
#: Forty rows of six columns on three latent directions, whose Q2 rises over the first two components.
RANK_THREE = pd.DataFrame(
    (_RNG.normal(size=(40, 3)) * [6.0, 4.0, 2.5]) @ _RNG.normal(size=(3, 6)) + _RNG.normal(size=(40, 6))
)
#: The same columns autoscaled, which the cross-validation helpers say they will scale again.
STANDARDISED = (X - X.mean()) / X.std()
#: Two classes, which the first column separates.
LABELS = pd.Series(np.where(X["a"] > 0, "high", "low"))
#: A replicated 2 x 2 design whose response has an interaction that no column of X reaches, so
#: the second component finds nothing left in Y that X can explain.
_A, _B = np.tile([-1.0, 1.0, -1.0, 1.0], 2), np.tile([-1.0, -1.0, 1.0, 1.0], 2)
DESIGN = pd.DataFrame({"a": _A, "b": _B})
INTERACTION = pd.DataFrame({"y": _A + 2.0 * _B + 0.5 * _A * _B})


def _with_an_empty_column(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(empty=np.nan)


def _curves() -> pd.DataFrame:
    """Five curves on a grid of 51 points, each a mix of two smooth shapes."""
    grid = np.linspace(0.0, 1.0, 51)
    return pd.DataFrame(_RNG.normal(size=(5, 2)) @ np.vstack([np.sin(np.pi * grid), grid**2]), columns=grid)


def _t_shaped(*, constant_f_column: bool = False, empty_f_column: bool = False) -> tuple[dict, DataFrameDict]:
    """Five materials of three properties, blended ten ways; Y follows the blends' properties."""
    rng = np.random.default_rng(0)
    blends = [f"b{i}" for i in range(10)]
    d_matrix = {"A": pd.DataFrame(rng.normal(size=(5, 3)), index=[f"m{i}" for i in range(5)], columns=list("pqr"))}
    f = pd.DataFrame(rng.random((10, 5)), index=blends, columns=d_matrix["A"].index)
    y = f.to_numpy() @ d_matrix["A"].to_numpy() @ rng.normal(size=(3, 2)) + 0.3 * rng.normal(size=(10, 2))
    if constant_f_column:
        f["m2"] = 0.5
    if empty_f_column:
        f["m2"] = np.nan
    blocks = {"F": {"A": f}, "Z": {}, "Y": {"Q": pd.DataFrame(y, index=blends, columns=["y1", "y2"])}}
    return d_matrix, DataFrameDict(blocks)


def _asca_with_a_combination_missing() -> ASCA:
    """Fit ASCA, interaction included, to two runs of five of the six combinations of a 2 x 3 design."""
    runs = [(a, b) for a in ("lo", "hi") for b in ("m1", "m2", "m3") if (a, b) != ("hi", "m3")] * 2
    values = pd.DataFrame(np.random.default_rng(0).standard_normal((10, 3)))
    return ASCA(n_components=1).fit(values, pd.DataFrame(runs, columns=["A", "B"]))


def _unbalanced_asca() -> ASCA:
    """Fit ASCA to a crossed 2 x 3 design with one cell short of its replicates."""
    rng = np.random.default_rng(1)
    design = pd.DataFrame([{"A": a, "B": b} for a in ("lo", "hi") for b in ("m1", "m2", "m3") for _ in range(4)])
    values = pd.DataFrame(rng.normal(size=(len(design), 3)), columns=["v0", "v1", "v2"])
    values.loc[design["A"] == "hi", "v0"] += 3.0
    keep = np.r_[False, np.ones(len(design) - 1, dtype=bool)]
    return ASCA(n_components=1).fit(values[keep].reset_index(drop=True), design[keep].reset_index(drop=True))


def _plsda_permutations_that_cannot_all_be_fitted() -> object:
    """Every second shuffled fit raises, as a shuffle that leaves nothing to fit does."""
    model = PLSDA(n_components=1).fit(X, LABELS)
    original, calls = PLSDA._clone_unfitted, itertools.count()

    def clone_that_may_not_fit(self: PLSDA) -> PLSDA:
        fresh = original(self)
        if next(calls) % 2:

            def refuse(*_args: object, **_kwargs: object) -> PLSDA:
                raise NotEnoughVarianceError("simulated: nothing left to fit")

            fresh.fit = refuse  # type: ignore[method-assign]
        return fresh

    with mock.patch.object(PLSDA, "_clone_unfitted", clone_that_may_not_fit):
        return model.permutation_test(X, LABELS, n_permutations=4, cv=None, random_state=0)


def _a_selector_with_its_own_randomness() -> object:
    """Count discoveries with a selector whose two identical calls return different names."""
    counts = iter([1, 2, 0])
    names = pd.DataFrame({"a": np.arange(8.0)}, index=[f"p{i}" for i in range(8)])
    response = pd.DataFrame({"u": np.arange(8.0)}, index=names.index)
    return count_discoveries_under_null(
        lambda _x, _y: [f"c{i}" for i in range(next(counts))], names, response, n_perm=1
    )


def _with_a_stuck_tag() -> dict[str, pd.DataFrame]:
    """Five aligned batches of six samples: one tag that varies, and one that holds a single value."""
    rng = np.random.default_rng(6)
    return {f"B{i}": pd.DataFrame({"temp": rng.normal(size=6), "stuck": 7.0}) for i in range(5)}


def _batches(*, flat: bool = False, lengths: tuple[int, ...] = (40, 40)) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(2)
    return {
        f"B{i}": pd.DataFrame({"temp": rng.normal(size=n).cumsum(), "setpoint": 50.0 if flat else rng.normal(size=n)})
        for i, n in enumerate(lengths)
    }


def _spiked_without_noise() -> dict[str, pd.DataFrame]:
    """LOWESS's robustness weights collapse on a noiseless trajectory with spikes."""
    spiked = np.linspace(0.0, 5.0, 100)
    spiked[[30, 31, 70]] += 20.0
    return {"B1": pd.DataFrame({"y": spiked})}


def _coded(names: Iterable[str]) -> list[Factor]:
    return [Factor(name=name, low=-1, high=1) for name in names]


def _two_level(names: str, replicates: int = 1) -> pd.DataFrame:
    """Return the 2^k factorial in coded units, ``replicates`` times over."""
    return pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=len(names))) * replicates, columns=list(names))


def _with_response(design: pd.DataFrame) -> pd.DataFrame:
    """Return the design with a response ``y`` that follows its first column."""
    noise = np.random.default_rng(3).normal(0.0, 0.3, len(design))
    return design.assign(y=10.0 + design.iloc[:, 0] + noise)


def _blends(decimals: int | None = None, *, off_the_simplex: bool = False) -> pd.DataFrame:
    """Ten blends of three components, a {3, 2} lattice, its centroid and three axial blends, with a response."""
    third, sixth = 1 / 3, 1 / 6
    blends = np.array(
        [
            *([1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5], [third, third, third]),
            *([2 * third, sixth, sixth], [sixth, 2 * third, sixth], [sixth, sixth, 2 * third]),
        ]
    )
    y = blends @ [10.0, 12.0, 8.0] + 6.0 * blends[:, 0] * blends[:, 1] + np.random.default_rng(1).normal(0, 0.5, 10)
    shown = blends if decimals is None else blends.round(decimals)
    frame = pd.DataFrame(shown, columns=["x1", "x2", "x3"]).assign(y=y)
    if off_the_simplex:
        frame.loc[7, "x1"] = 0.75  # this blend sums to 1.083
    return frame


def _feed_q_only_with_a_low() -> pd.DataFrame:
    """With feed Q, A is always run low, so A:feed cannot be estimated."""
    runs = [(a, b, "P") for a, b in itertools.product([-1, 1], repeat=2)] * 2
    runs += [(-1, b, "Q") for b in (-1, 1, -1, 1)]
    frame = pd.DataFrame(runs, columns=["A", "B", "feed"])
    return frame.assign(y=5 + frame["A"] + 2 * frame["B"] + np.random.default_rng(4).normal(0, 0.1, len(frame)))


def _plackett_burman_runs() -> pd.DataFrame:
    """Twelve runs for eight factors, too few for the default interactions model."""
    design = generate_design(_coded([f"X{i}" for i in range(1, 9)]), "plackett_burman", n_center_points=0).design
    return _with_response(design.drop(columns="RunOrder"))


def _reactor() -> pd.DataFrame:
    """Return a replicated 2^2 factorial in actual units, T from 100 to 200 and P from 1 to 3."""
    coded = _two_level("TP", replicates=2)
    y = 10 + coded["T"] + 2 * coded["P"] + coded["T"] * coded["P"] + np.random.default_rng(5).normal(0, 0.1, 8)
    return pd.DataFrame({"T": 150 + 50 * coded["T"], "P": 2 + coded["P"], "y": y})


def _tiny_spans_far_from_zero() -> pd.DataFrame:
    """Return a two-factor CCD whose spans are tiny next to their distance from zero, so the fit loses rank."""
    x = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1], [-1.414, 0], [1.414, 0], [0, -1.414], [0, 1.414], [0, 0]])
    y = 60 + 4 * x[:, 0] + 2 * x[:, 1] - 3 * x[:, 0] ** 2 - x[:, 1] ** 2 + np.linspace(-0.2, 0.2, 9)
    return pd.DataFrame({"T": 1e6 + 0.01 * x[:, 0], "P": 1e7 + 0.1 * x[:, 1], "y": y})


def _quadratic_model(response: str = "y") -> dict:
    """Return a second-order model in two coded factors, as analyze_experiment reports one."""
    terms = {"Intercept": 40.0, "A": 5.0, "B": -2.0, "I(A ** 2)": -3.0, "I(B ** 2)": -1.5}
    return {
        "response_name": response,
        "factor_names": ["A", "B"],
        "coefficients": [{"term": term, "coefficient": value} for term, value in terms.items()],
    }


def _goals_without_names() -> list[dict]:
    return [{"goal": "maximize", "low": 30.0, "high": 45.0}] * 2


#: Two factors in actual units, and a limit that the corner (150, 60) breaks.
_REGION = DesignRegion([Factor(name="T", low=100, high=150), Factor(name="D", low=20, high=60)], ["3*T + 5*D <= 600"])


#: One compound in mg/kg, for which a limit of 50 is one in ug/kg.
_LIMIT_IN_ANOTHER_UNIT = pd.DataFrame({"compound": [0.0, 0.2, 0.5, 1.0, 2.0, 4.0]})


def _panel(*, missing_cell: bool) -> pd.DataFrame:
    """Three panelists score four products twice on one attribute; P2 may leave one product out."""
    rng = np.random.default_rng(0)
    rows = [
        {"panelist_id": panelist, "session": 1, "product": product, "attribute": "A", "replicate": replicate}
        | {"score": 5.0 + i + rng.normal(0.0, 0.3)}
        for panelist in ("P0", "P1", "P2")
        for i, product in enumerate(["prod0", "prod1", "prod2", "prod3"])
        for replicate in (1, 2)
    ]
    panel = pd.DataFrame(rows)
    if missing_cell:
        panel = panel[~((panel["panelist_id"] == "P2") & (panel["product"] == "prod1"))]
    return panel


def _dunnett_whose_fit_fails() -> object:
    with mock.patch.object(_designed, "_scipy_dunnett", side_effect=np.linalg.LinAlgError("singular")):
        return dunnett_vs_control(_panel(missing_cell=False), factor="product", control="prod0")


def _descriptive_analysis_of_an_incomplete_panel() -> object:
    panel = _panel(missing_cell=True)
    products = pd.DataFrame({"product": ["prod0", "prod1", "prod2", "prod3"], "d": range(4)})
    return analyze_descriptive(validate_descriptive(panel, products, mode="observational"), find_predictive=False)


def _mixed_logit_fit(n_draws: int, **bounds: float) -> object:
    """Fit 30 respondents' picks between two brands in six tasks, with the module's bounds patched."""
    rng = np.random.default_rng(0)
    picked = rng.random((30, 6)) < 1 / (1 + np.exp(-rng.normal(0.5, 1.0, (30, 1))))
    data = pd.DataFrame(
        {
            "respondent": np.repeat(np.arange(30), 12),
            "set": np.tile(np.repeat(np.arange(6), 2), 30),
            "brand": ["ours", "theirs"] * 180,
            "choice": np.stack([picked, ~picked], axis=2).ravel().astype(int),
        }
    )
    brand = [{"name": "brand", "type": "categorical", "levels": ["ours", "theirs"]}]
    with mock.patch.multiple(_mixed_logit, **bounds) if bounds else contextlib.nullcontext():
        return choice_mixed_logit(data, brand, n_draws=n_draws, random_state=0)


def _latent_class_fit(**patched: object) -> object:
    """Fit two classes to 30 respondents' picks between two brands in six tasks, with the module's names patched."""
    rng = np.random.default_rng(0)
    picked = rng.random((30, 6)) < 1 / (1 + np.exp(-np.repeat([2.0, -2.0], 15)[:, None]))
    data = pd.DataFrame(
        {
            "respondent": np.repeat(np.arange(30), 12),
            "set": np.tile(np.repeat(np.arange(6), 2), 30),
            "brand": ["ours", "theirs"] * 180,
            "choice": np.stack([picked, ~picked], axis=2).ravel().astype(int),
        }
    )
    brand = [{"name": "brand", "type": "categorical", "levels": ["ours", "theirs"]}]
    with mock.patch.multiple(_latent_class, **patched):
        return choice_latent_class(data, brand, 2, random_state=0)


def _singular(*_: object) -> np.ndarray:
    raise np.linalg.LinAlgError("The likelihood is not curved like a maximum at the fit.")


def _loose_second_class(_: object, theta: np.ndarray, __: str) -> np.ndarray:
    """Return a covariance whose second class's part-worth has a standard error of 1000, in scaled units."""
    return np.diag(np.where(np.arange(len(theta)) == 1, 1e6, 1e-2))


#: Each warning, by estimator family: the call that raises it, and a pattern its message matches.
CASES: dict[str, tuple[Callable[[], object], str]] = {
    # PCA and its relatives
    "PCA: more components than the data hold": (
        lambda: PCA(n_components=5).fit(X),
        r"more than can be computed from data",
    ),
    "PCA: fewer components than the count was cut to": (
        lambda: PCA(n_components=5, algorithm="nipals").fit(X.iloc[:4] - X.iloc[:4].mean()),
        r"^The data have variance for 3 components only, so that many were fitted, not 4\.$",
    ),
    "PLS: a score that no column of Y can give": (
        lambda: PLS(n_components=1).fit(X, Y).score(X, Y * np.nan),
        r"^The score is NaN: no column of Y has enough observed values",
    ),
    "PCA TSR: too few passes for the imputed cells to settle": (
        lambda: PCA(n_components=2, algorithm="tsr", max_iter=1).fit(STANDARDISED.mask(_RNG.random((30, 4)) < 0.2)),
        "PCA TSR: the imputed cells were still changing",
    ),
    "PCA: a block that was not centered": (
        lambda: PCA(n_components=1).fit(X + 5.0),
        "PCA centers nothing",
    ),
    "OPLS: a block that was not centered, without scaling": (
        lambda: OPLS(n_orthogonal_components=1, scale=False).fit(X + 5.0, Y - Y.mean()),
        r"OPLS\(scale=False\) fits no intercept",
    ),
    "PCA: a column with nothing observed": (
        lambda: PCA(n_components=1, algorithm="nipals").fit(_with_an_empty_column(STANDARDISED)),
        r"Block X has columns with no observed values",
    ),
    "PCA ek: folds that cannot reach the components": (
        lambda: PCA.select_n_components(X, max_components=4, cv=10, cv_scheme="ek", random_state=0),
        r"cv_scheme='ek' can evaluate at most",
    ),
    "PCA: a criterion that never turns over": (
        lambda: PCA.select_n_components(RANK_THREE, max_components=2, cv=5, cv_scheme="ekf", random_state=0),
        r"did not turn over",
    ),
    "PCA: cross-validation that supports no component": (
        lambda: PCA.select_n_components(X, random_state=0),
        r"Cross-validation supports no component",
    ),
    "PLS: cross-validation that supports no component": (
        lambda: PLS.select_n_components(X, NOISE, cv=5, n_repeats=1, random_state=0),
        r"Cross-validation supports no component",
    ),
    "MBPLS: cross-validation that supports no component": (
        lambda: MBPLS.select_n_components(
            {"p": X[["a", "b"]], "q": X[["c", "d"]]}, NOISE, cv=5, n_repeats=1, random_state=0
        ),
        r"Cross-validation supports no component",
    ),
    "PCA ekf: data that are already autoscaled": (
        lambda: PCA.select_n_components(STANDARDISED, max_components=2, cv=5, cv_scheme="ekf", random_state=0),
        r"X is already centered and unit-variance scaled",
    ),
    "PCA: rows too sparse to estimate their scores": (
        lambda: PCA(n_components=2).fit(X).diagnose(X.iloc[:2].assign(b=np.nan, c=np.nan, d=np.nan)),
        r"too few observed values to estimate 2 scores",
    ),
    "PCA: the T² limit's judged_rows left at its default": (
        lambda: hotellings_t2_limit(0.95, 2, 20),
        r"judged_rows",
    ),
    "MBPCA: a column with nothing observed": (
        lambda: MBPCA(n_components=1).fit({"p": X[["a", "b"]], "q": _with_an_empty_column(X[["c", "d"]])}),
        r'Block X\["q"\] has columns with no observed values',
    ),
    "FPCA: more components than the curves support": (
        lambda: FPCA(n_components=9).fit(_curves()),
        r"components were asked for, but 5 curves",
    ),
    # Plots of a designed experiment
    "visualize_doe: runs drawn in actual units": (
        lambda: visualize_doe(
            plot_type="contour",
            analysis_results={"coefficients": [{"term": "A", "coefficient": 1.0}]},
            design_data=[{"A": 150.0, "B": 1.0}, {"A": 200.0, "B": -1.0}],
            factors_to_plot=["A", "B"],
        ),
        r"beyond 3 coded units",
    ),
    # PLS and its relatives
    "PLS: copy is deprecated": (
        lambda: PLS(n_components=1, copy=True).fit(X, Y),
        r"PLS\.copy is deprecated",
    ),
    "PLS: blocks that are not centered": (
        lambda: PLS(n_components=1, scale=False).fit(X + 100.0, Y - Y.mean()),
        r"PLS\(scale=False\) fits no intercept",
    ),
    "PLS: a column of X with nothing observed": (
        lambda: PLS(n_components=1).fit(_with_an_empty_column(X), Y),
        r"Block X has columns with no observed values",
    ),
    "PLS: a column of Y with nothing observed": (
        lambda: PLS(n_components=1).fit(X, _with_an_empty_column(Y)),
        r"Block Y has columns with no observed values",
    ),
    "PLS: more components than the data hold": (
        lambda: PLS(n_components=5).fit(X, Y),
        r"more than can be computed from data",
    ),
    "PLS: nothing left in Y that X can explain": (
        lambda: PLS(n_components=2).fit(DESIGN, INTERACTION),
        r"nothing left in Y that X can explain",
    ),
    "PLS: a target that its components cannot reach": (
        lambda: PLS(n_components=1).fit(X, X[["a", "b"]]).invert([1.0, -1.0]),
        r"The model cannot reach y_desired",
    ),
    "PLS: centering and scaling outside the folds": (
        lambda: PLS.select_n_components(
            X, Y, max_components=2, cv=5, n_repeats=1, scale_inside_folds=False, random_state=0
        ),
        r"scale_inside_folds=False leaks",
    ),
    "PLS: cross-validation criteria on data that are already autoscaled": (
        lambda: PLS.compare_cv_criteria(STANDARDISED, Y, max_components=2, random_state=0),
        r"X is already centered and unit-variance scaled",
    ),
    "OPLS: copy is deprecated": (
        lambda: OPLS(n_orthogonal_components=1, copy=True).fit(X, Y),
        r"OPLS\.copy is deprecated",
    ),
    "OPLS: more components than the data hold": (
        lambda: OPLS(n_orthogonal_components=4).fit(X, Y),
        r"more than can be computed from data",
    ),
    "PLSDA: copy is deprecated": (
        lambda: PLSDA(n_components=1, copy=True).fit(X, LABELS),
        r"PLSDA\.copy is deprecated",
    ),
    "PLSDA: a column with nothing observed, named by the PLS it fits": (
        lambda: PLSDA(n_components=1).fit(_with_an_empty_column(X), LABELS),
        r"Block X has columns with no observed values",
    ),
    "PLSDA: permutations that cannot be fitted": (
        _plsda_permutations_that_cannot_all_be_fitted,
        r"permutations could not be fitted",
    ),
    "PRM: weight_tol is deprecated": (
        lambda: PRM(n_components=1, weight_tol=1e-4).fit(X, Y),
        r"PRM\.weight_tol is deprecated",
    ),
    "PRM: too few reweighting passes": (
        lambda: PRM(n_components=1, max_weight_iter=1).fit(X, Y),
        r"PRM: the reweighting stopped at max_weight_iter=1",
    ),
    "PRM: copy is deprecated": (
        lambda: PRM(n_components=1, copy=True).fit(X, Y),
        r"PRM\.copy is deprecated",
    ),
    "PRM: more components than the data hold, from the PLS it fits": (
        lambda: PRM(n_components=5).fit(X, Y),
        r"more than can be computed from data",
    ),
    "MBPLS: nothing left in Y that X can explain": (
        lambda: MBPLS(n_components=2).fit({"a": DESIGN[["a"]], "b": DESIGN[["b"]]}, INTERACTION),
        r"nothing left in Y that X can explain",
    ),
    "MBPLS: a column with nothing observed": (
        lambda: MBPLS(n_components=1).fit({"p": X[["a", "b"]], "q": _with_an_empty_column(X[["c", "d"]])}, Y),
        r'Block X\["q"\] has columns with no observed values',
    ),
    "MBPLS: the randomization test's seed is deprecated": (
        lambda: randomization_test_mbpls(
            MBPLS(n_components=1).fit({"p": X[["a", "b"]], "q": X[["c", "d"]]}, Y),
            {"p": X[["a", "b"]], "q": X[["c", "d"]]},
            Y,
            n_permutations=2,
            seed=0,
        ),
        r"randomization_test_mbpls\(seed=\.\.\.\) is deprecated",
    ),
    "check_predictive_signal: its seed is deprecated": (
        lambda: check_predictive_signal(X, Y, n_components=1, n_perm=2, seed=0),
        r"check_predictive_signal\(seed=\.\.\.\) is deprecated since 2\.7\.0",
    ),
    "count_discoveries_under_null: its seed is deprecated": (
        lambda: count_discoveries_under_null(lambda _x, _y: ["a"], X, Y, n_perm=2, seed=0),
        r"count_discoveries_under_null\(seed=\.\.\.\) is deprecated since 2\.7\.0",
    ),
    "TPLS: a column with no variance": (
        lambda: TPLS(n_components=1, d_matrix=_t_shaped(constant_f_column=True)[0]).fit(
            _t_shaped(constant_f_column=True)[1]
        ),
        r"has columns with no variance",
    ),
    "TPLS: a column with nothing observed": (
        lambda: TPLS(n_components=1, d_matrix=_t_shaped(empty_f_column=True)[0]).fit(_t_shaped(empty_f_column=True)[1]),
        r"has columns with no observed values",
    ),
    "TPLS: a new row with a value in a column the fit left out": (
        lambda: (
            TPLS(n_components=1, d_matrix=_t_shaped(constant_f_column=True)[0])
            .fit(_t_shaped(constant_f_column=True)[1])
            .diagnose(_t_shaped()[1])
        ),
        r"^Rows differ from the training data in columns that the fit left out",
    ),
    "TPLS: a component that does not converge": (
        lambda: TPLS(n_components=1, d_matrix=_t_shaped()[0], max_iter=1).fit(_t_shaped()[1]),
        r"TPLS NIPALS did not converge within max_iter=1",
    ),
    "AdaptivePLS: its batch PLS finds nothing left in Y": (
        lambda: AdaptivePLS(n_components=2).fit(DESIGN, INTERACTION),
        r"nothing left in Y that X can explain",
    ),
    # Correspondence analysis and its relatives
    "CA: more axes than the table has": (
        lambda: CA(n_components=2).fit(pd.DataFrame([[10, 20, 30, 40], [20, 40, 60, 80], [30, 10, 5, 1]], dtype=float)),
        r"Asked for 2 axes",
    ),
    "MCA: more axes than the table has, from CA's fit": (
        lambda: MCA(n_components=9).fit(pd.DataFrame({"g": list("xxyyzz"), "h": list("uvuvuv")})),
        r"Asked for 9 axes",
    ),
    "FAMD: more axes than the table has": (
        lambda: FAMD(n_components=9).fit(X.assign(group=LABELS)),
        r"Asked for 9 axes",
    ),
    "MFA: more axes than the table has": (
        lambda: MFA({"p": ["a", "b"], "q": ["c", "d"]}, n_components=9).fit(X),
        r"Asked for 9 axes",
    ),
    # The other analyses
    "ASCA: terms that the design cannot tell apart": (
        _asca_with_a_combination_missing,
        r"The design cannot tell its terms apart",
    ),
    "ASCA: a term that the others span is not tested": (
        lambda: _asca_with_a_combination_missing().permutation_test(n_permutations=9, random_state=0),
        r"Term 'A' cannot be tested",
    ),
    "ASCA: an unbalanced design": (
        _unbalanced_asca,
        r"The design is unbalanced",
    ),
    "GPA: stopped before the residual settled": (
        lambda: GPA(max_iter=1).fit({name: X.iloc[:6, i : i + 2] * (i + 1) for i, name in enumerate("pqr")}),
        r"GPA stopped after max_iter=1 rounds",
    ),
    "Null counts: a selector with randomness of its own": (
        _a_selector_with_its_own_randomness,
        r"select\(\) returned different names on two identical calls",
    ),
    "Projection: TSR asked for without the training residuals": (
        lambda: operator_for_pattern(
            np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            np.array([4.0, 1.0]),
            np.array([True, True, False]),
        ),
        r"method='tsr' was asked for without the training residuals",
    ),
    # Batch data
    "Batch: a tag with no variance gets zero weight in batch_dtw": (
        lambda: batch_dtw(_batches(flat=True), ["temp", "setpoint"], "B0", {"show_progress": False}),
        r"zero weight: 'setpoint'",
    ),
    "Batch: a batch shorter than the smoothing window": (
        lambda: smooth_trajectories(_batches(lengths=(40, 7)), window=21),
        r"shorter than window=21",
    ),
    "Batch: a run between two gaps shorter than the smoothing window": (
        lambda: smooth_trajectories({"B": pd.DataFrame({"y": [*range(12), np.nan, *range(5)]})}, window=11),
        r"a run of observed samples shorter than window=11",
    ),
    "Batch: an age read from row numbers that run on over the batches": (
        lambda: f_agemax(
            pd.concat(_batches(), names=["batch", None]).reset_index("batch").reset_index(drop=True), ["temp"], "batch"
        ),
        r"not an age within the batch",
    ),
    "Batch: an age read from such row numbers, through BatchFeatureExtractor": (
        lambda: BatchFeatureExtractor(features=("agemin", "agemax")).fit_transform(
            {"B0": pd.DataFrame({"y": [1.0, 2.0]}), "B1": pd.DataFrame({"y": [3.0, 1.0]}, index=[2, 3])}
        ),
        r"not an age within the batch",
    ),
    "Batch: LOWESS's robustness weights collapse": (
        lambda: smooth_trajectories(_spiked_without_noise(), method="lowess", frac=0.2),
        r"robustness weights collapsed",
    ),
    "Batch: a tag with a zero range": (
        lambda: determine_scaling(_batches(flat=True), columns_to_align=["temp", "setpoint"]),
        r"tags with a zero range",
    ),
    "Batch: a tag with a zero range, through BatchScaler": (
        lambda: BatchScaler(columns_to_align=["temp", "setpoint"]).fit(_batches(flat=True)),
        r"tags with a zero range",
    ),
    "Batch: a tag with a zero range, through DTWAligner": (
        lambda: DTWAligner(["temp", "setpoint"], reference_batch="B0", settings={"show_progress": False}).fit(
            _batches(flat=True)
        ),
        r"tags with a zero range",
    ),
    "Batch: the alignment stops at maximum_iterations": (
        lambda: batch_dtw(
            {name: frame + 0.1 * i for i, (name, frame) in enumerate(_batches(lengths=(30, 36, 42)).items())},
            ["temp", "setpoint"],
            "B0",
            {"show_progress": False, "maximum_iterations": 3, "tolerance": -1},
        ),
        r"stopped after 3 iterations",
    ),
    "Batch: an area of a tag not measured at the end": (
        lambda: f_area(pd.DataFrame({"t": [0.0, 1.0, 2.0], "y": [1.0, 1.0, np.nan]}), "t", ["y"]),
        r"area is that of the measured part",
    ),
    "Batch: a tag of BatchPCA with one value in all the data": (
        lambda: BatchPCA(n_components=1).fit(_with_a_stuck_tag()),
        r"BatchPCA: these tags .*\['stuck'\]",
    ),
    "Batch: a tag of BatchPLS with one value in all the data": (
        lambda: BatchPLS(n_components=1).fit(
            _with_a_stuck_tag(), pd.DataFrame({"q": [1.0, 3.0, 2.0, 5.0, 4.0]}, index=list(_with_a_stuck_tag()))
        ),
        r"BatchPLS: these tags .*\['stuck'\]",
    ),
    # Designed experiments: generating and reading a design
    "Design: a fraction replaced by one that splits into the blocks": (
        lambda: generate_design(_coded("ABCDE"), "fractional_factorial", n_blocks=8),
        r"cannot be split into 8 blocks",
    ),
    "Design: blocks of a CCD's cube that confound an interaction": (
        lambda: generate_design(_coded("ABCD"), "ccd", n_blocks=5),
        r"confounds .+ with blocks",
    ),
    "Design: blocks that leave a Doehlert design short of the quadratic model": (
        lambda: generate_design(_coded("AB"), "doehlert", n_center_points=1, n_blocks=3, random_state=0),
        r"cannot fit the quadratic model it is built for in 3 blocks",
    ),
    "Design: a budget that falls between two fractions": (
        lambda: generate_design(_coded("ABCDE"), "fractional_factorial", budget=12, n_center_points=0),
        r"run\(s\) for the fraction",
    ),
    "Design: a DSD with no degrees of freedom for error": (
        lambda: generate_design(_coded("ABCDEF"), "dsd", n_center_points=1),
        r"leaves no degrees of freedom for error",
    ),
    "Design: an optimal design of the default size with no degrees of freedom for error": (
        lambda: generate_design(_coded("AB"), "d_optimal", model_type="quadratic"),
        r"no budget was given, and the default is 6 runs for 6 coefficients",
    ),
    "Design: axial runs beyond the factors' ranges": (
        lambda: generate_design(_coded("AB"), "ccd", alpha="rotatable"),
        r"sets factors beyond the ranges given",
    ),
    "Design: hard_to_change that the optimal search ignores": (
        lambda: generate_design(_coded("ABC"), "d_optimal", budget=12, hard_to_change=["A"], n_blocks=2),
        r"hard_to_change=\['A'\] is ignored",
    ),
    "Design: no Plackett-Burman design of the smallest size": (
        lambda: generate_design(_coded([f"x{i}" for i in range(232)]), "plackett_burman", n_center_points=0),
        r"No 236-run Plackett-Burman design is built here",
    ),
    "Design: a small composite design with an imprecise coefficient": (
        lambda: generate_design(_coded("ABCDEFG"), "ccd", cube="plackett_burman", alpha="face_centered"),
        r"-run Plackett-Burman cube estimates \w:\w with 1\d\.\d times the variance",
    ),
    "Design: a small composite design that is not rotatable": (
        lambda: generate_design(_coded("ABC"), "ccd", cube="fractional", alpha="rotatable"),
        r"it is not rotatable: its 4-run cube aliases A with B:C",
    ),
    "Design: a supersaturated budget that aliases factors": (
        lambda: generate_design(_coded("ABCD"), "supersaturated", budget=4),
        r"pair\(s\) of factors are fully aliased",
    ),
    "Design: actual units, to evaluate_design": (
        lambda: evaluate_design(_two_level("AB").assign(A=lambda d: 150 + 50 * d["A"]), metric=["d_efficiency"]),
        r"evaluate_design expects factor settings in coded units",
    ),
    "Design: actual units, to variance_dispersion": (
        lambda: variance_dispersion(
            _two_level("AB").assign(A=lambda d: 150 + 50 * d["A"]), model="main_effects", radii=3, n_directions=50
        ),
        r"variance_dispersion expects factor settings in coded units",
    ),
    "Design: a run sheet with a setting outside its range": (
        lambda: read_run_sheet(pd.DataFrame({"T": [100.0, 200.0]}), [Factor(name="T", low=100, high=150)]),
        r"The run sheet sets factors outside their ranges",
    ),
    "Design: a run sheet with a result and no setting": (
        lambda: read_run_sheet(
            pd.DataFrame({"T": [100.0, None], "y": [1.0, 2.0]}), [Factor(name="T", low=100, high=150)]
        ),
        r"The run sheet has 1 row\(s\) with a value but no setting",
    ),
    # Designed experiments: augmenting a design
    "Augment: metrics that cannot be computed": (
        lambda: augment_design(_two_level("AB").rename(columns={"A": "feed rate"}), "replicate"),
        r"Design metrics were not computed",
    ),
    "Augment: a CCD built on a cube that aliases interactions": (
        lambda: augment_design(_two_level("ABC").assign(D=lambda d: d["A"] * d["B"] * d["C"]), "upgrade_to_rsm"),
        r"the upgraded design supports only",
    ),
    "Augment: existing runs outside the region": (
        lambda: augment_design(
            _two_level("TD"), "add_runs_optimal", n_additional_runs=6, target_model="quadratic", region=_REGION
        ),
        r"1 run\(s\) of the existing design lie outside the region",
    ),
    # Designed experiments: analyzing the runs
    "Analysis: blends rounded for printing": (
        lambda: analyze_experiment(_blends(3), response_column="y", model="scheffe_quadratic"),
        r"not to 1 exactly",
    ),
    "Analysis: mixture components that the runs do not tell from the process factors": (
        lambda: analyze_experiment(
            pd.DataFrame(
                [[0.2, 0.8, 0.8], [0.6, 0.4, 0.4], [0.9, 0.1, 0.1], [0.4, 0.6, 0.6], [0.5, 0.5, 0.5]],
                columns=["x1", "x2", "z"],
            ).assign(y=[1.0, 2.0, 4.0, 3.0, 2.5]),
            response_column="y",
            model="-1 + x1 + x2 + x1:z",
        ),
        r"x1, x2 were taken as the components .* \(x1, z\) would do as well",
    ),
    "Analysis: a Scheffe model of blends that do not sum to 1": (
        lambda: analyze_experiment(_blends(off_the_simplex=True), response_column="y", model="scheffe_linear"),
        r"the Scheffe model holds no constant",
    ),
    "Analysis: an interaction that no run can estimate": (
        lambda: analyze_experiment(_feed_q_only_with_a_low(), response_column="y", analysis_type="coefficients"),
        r"fitted without A:feed",
    ),
    "Analysis: too few runs for the default interactions model": (
        lambda: analyze_experiment(_plackett_burman_runs(), response_column="y", analysis_type="coefficients"),
        r"the main-effects model was fitted instead",
    ),
    "Analysis: a factor that separates a binomial response": (
        lambda: analyze_experiment(
            _two_level("AB", replicates=2).assign(y=lambda d: (d["A"] > 0).astype(float)),
            response_column="y",
            model="A + B",
            analysis_type="glm",
            family="binomial",
        ),
        r"The results separate: the model takes",
    ),
    "Analysis: a run with no response": (
        lambda: analyze_experiment(
            _with_response(_two_level("AB", replicates=2)).assign(y=lambda d: d["y"].where(d.index > 0)),
            response_column="y",
            model="A + B",
        ),
        r"1 run\(s\) with a missing response, factor setting or weight were left out",
    ),
    "Analysis: a run where a term has no value": (
        lambda: analyze_experiment(
            _with_response(_two_level("AB", replicates=2)).assign(A=lambda d: d["A"] + 3.0 * (d.index > 0)),
            response_column="y",
            model="I(A ** 0.5) + B",
            analysis_type="coefficients",
        ),
        r"^1 run\(s\), labelled \[0\], were left out of the fit",
    ),
    "Linear model: a run with no response": (
        lambda: lm(
            "y ~ A + B",
            _with_response(_two_level("AB", replicates=2)).assign(y=lambda d: d["y"].where(d.index > 0)),
        ),
        r"^1 run\(s\) with a missing response",
    ),
    "Analysis: a Block column that an explicit formula leaves out": (
        lambda: analyze_experiment(
            _with_response(_two_level("AB", replicates=2)).assign(Block=[1] * 4 + [2] * 4),
            response_column="y",
            model="A + B",
        ),
        r"blocks are not added to an explicit formula",
    ),
    "Analysis: whole plots analyzed by ordinary least squares": (
        lambda: analyze_experiment(
            _with_response(_two_level("AB", replicates=2)).assign(WholePlot=[1, 1, 2, 2, 3, 3, 4, 4]),
            response_column="y",
            model="A + B",
            analysis_type="coefficients",
        ),
        r"grouped into whole plots",
    ),
    "Analysis: a model that changes once its factors are coded": (
        lambda: analyze_experiment(
            _reactor(), response_column="y", model="y ~ T + T:P", analysis_type="coefficients", coding="coded"
        ),
        r"On the coded scale this model fits the data differently",
    ),
    "Analysis: units that lose the fit's rank, coded": (
        lambda: analyze_experiment(
            _tiny_spans_far_from_zero(),
            response_column="y",
            model="quadratic",
            analysis_type="coefficients",
            coding="coded",
        ),
        r"the fit as given lost rank in floating point",
    ),
    "Analysis: units that lose the model matrix's rank": (
        lambda: analyze_experiment(
            _tiny_spans_far_from_zero(), response_column="y", model="quadratic", analysis_type="coefficients"
        ),
        r"in the factors' units the model matrix lost rank",
    ),
    "Analysis: terms the design cannot estimate": (
        lambda: analyze_experiment(
            _with_response(_two_level("AB", replicates=2)),
            response_column="y",
            model="A + B + A:B + I(A**2)",
            analysis_type="coefficients",
        ),
        r"not estimable from this design",
    ),
    "Marginal means: runs that are not balanced": (
        lambda: marginal_means_prediction(
            pd.DataFrame({"A": [1, 1, 1, 2], "B": [1, 2, 1, 2]}), [1.0, 2.0, 3.0, 4.0], {"A": 1, "B": 2}
        ),
        r"The runs are not balanced",
    ),
    "Marginal means: an interaction that is a third factor": (
        lambda: marginal_means_prediction(
            pd.DataFrame({"A": [1, 1, 2, 2], "B": [1, 2, 1, 2], "C": [1, 2, 2, 1]}),
            [1.0, 2.0, 3.0, 4.0],
            {"A": 1, "B": 2, "C": 1},
            interactions=[("A", "B")],
        ),
        r"do not tell each interaction from the other terms",
    ),
    "OMARS: a design without the OMARS structure": (
        lambda: analyze_omars(_two_level("ABC", replicates=2).iloc[:-1], np.linspace(1.0, 2.0, 15)),
        r"does not have the OMARS structure",
    ),
    "GO-SSD: groups that are not orthogonal to each other": (
        lambda: analyze_go_ssd(
            _two_level("ABC", replicates=2).iloc[:-1], np.linspace(1.0, 2.0, 15), groups=[["A"], ["B", "C"]]
        ),
        r"The groups are not orthogonal to each other",
    ),
    # Designed experiments: optimizing the responses
    "Optimize: goals matched to models by position": (
        lambda: optimize_responses([_quadratic_model("y1"), _quadratic_model("y2")], goals=_goals_without_names()),
        r"Matching goals to fitted models by position",
    ),
    "Optimize: a region that the method ignores": (
        lambda: optimize_responses([_quadratic_model()], method="stationary_point", region=DesignRegion(_coded("AB"))),
        r"region is honored by 'desirability', 'pareto_front' and, for a box region, the steepest paths",
    ),
    "Optimize: a limit that the steepest path leaves out": (
        lambda: optimize_responses(
            [_quadratic_model()], method="steepest_ascent", region=DesignRegion(_coded("AB"), ["A * B <= 0.5"])
        ),
        r"turns along linear limits only; it leaves out \['A \* B <= 0\.5'\]",
    ),
    "Optimize: limits that no setting reaches": (
        lambda: optimize_responses(
            [_quadratic_model()], goals=[{"response": "y", "goal": "maximize", "low": 500.0, "high": 600.0}]
        ),
        r"the composite desirability is 0",
    ),
    "Optimize: search_bounds that ridge analysis cannot follow": (
        lambda: optimize_responses(
            [_quadratic_model()], method="ridge_analysis", search_bounds={"A": (0.0, 2.0), "B": (-2.0, 2.0)}
        ),
        r"cannot follow search_bounds",
    ),
    "Optimize: a goal on the inverse of a response": (
        lambda: optimize_responses(
            [_quadratic_model() | {"model_summary": {"transform": "inverse"}}],
            goals=[{"response": "y", "goal": "maximize", "low": 0.0, "high": 100.0}],
        ),
        r"a larger value is a smaller response",
    ),
    "Optimize: limits that may be in the response's own units": (
        lambda: optimize_responses(
            [_quadratic_model() | {"model_summary": {"transform": "sqrt", "response_min": 1.0, "response_max": 10.0}}],
            goals=[{"response": "y", "goal": "target", "low": 5.0, "high": 50.0}],
        ),
        r"If it is in the response's own units, give it on the model's scale: low=2\.23607, high=7\.07107",
    ),
    # Monitoring
    "Control chart: calculate_limits(s=...) is deprecated": (
        lambda: ControlChart().calculate_limits(np.random.default_rng(6).normal(size=30), s=1.0),
        r"calculate_limits\(s=\.\.\.\) is deprecated",
    ),
    "OLS: as many rows as coefficients": (
        lambda: OLS().fit([1.0, 2.0], [1.0, 3.0]),
        r"none is left to estimate the error from",
    ),
    "Cpk: a column with no spread": (
        lambda: calculate_cpk(pd.DataFrame({"x": [5.0] * 10}), "x", specifications=(4.0, 6.0)),
        r"spread is zero or non-finite",
    ),
    "Cpk: neither specification": (
        lambda: calculate_cpk(pd.DataFrame({"x": [5.0, 6.0, 8.0]}), "x"),
        r"Neither specification limit was given",
    ),
    # Sensory analysis
    "Sensory: a panelist who left out a product, to the MAM": (
        lambda: mixed_assessor_model(_panel(missing_cell=True)),
        r"a panelist did not score every product",
    ),
    "Sensory: a panelist who left out a product, through analyze_descriptive": (
        _descriptive_analysis_of_an_incomplete_panel,
        r"a panelist did not score every product",
    ),
    "Sensory: scores off the assumed scale, to boundary_occupancy": (
        lambda: boundary_occupancy(_panel(missing_cell=False).assign(score=lambda panel: 10 * panel["score"])),
        r"boundary_occupancy: 24 of 24 scores lie outside the scale from lo=0 to hi=10",
    ),
    "Sensory: scores off the assumed scale, to detection_rate": (
        lambda: detection_rate(_panel(missing_cell=False).assign(score=lambda panel: 10 * panel["score"])),
        r"detection_rate: 24 of 24 scores lie outside the scale from lo=0 to hi=10",
    ),
    "Sensory: an attribute whose Tukey fit fails": (
        lambda: tukey_hsd(_panel(missing_cell=False).assign(score="absent"), factor="product"),
        r"tukey_hsd leaves out the attribute 'A': its fit failed \(ValueError: could not convert string",
    ),
    "Sensory: an attribute whose Dunnett fit fails": (
        _dunnett_whose_fit_fails,
        r"dunnett_vs_control leaves out the attribute 'A': its fit failed \(LinAlgError: singular\)",
    ),
    "Chemistry: a limit of detection above detected values, to apply_transform": (
        lambda: apply_transform(_LIMIT_IN_ANOTHER_UNIT, lod={"compound": 50.0}),
        r"the limit of detection is above detected values",
    ),
    "Chemistry: a limit of detection above detected values, to classify_zero_states": (
        lambda: classify_zero_states(_LIMIT_IN_ANOTHER_UNIT, lod={"compound": 50.0}),
        r"the limit of detection is above detected values",
    ),
    "Choice design: a prior so wide that a few points give most of the D-error": (
        lambda: choice_d_error(
            pd.DataFrame({"set": [1, 1, 2, 2], "size": ["small", "large"] * 2, "price": [2.0, 3.0, 3.0, 2.0]}),
            [
                {"name": "size", "type": "categorical", "levels": ["small", "large"]},
                {"name": "price", "low": 2, "high": 3},
            ],
            prior_covariance=4 * np.eye(2),
            random_state=0,
        ),
        r"The D-error averaged over the prior is uncertain",
    ),
    "Mixed logit: respondents' estimates on few effective draws": (
        lambda: _mixed_logit_fit(10),
        r"fewer than 20 effective draws",
    ),
    "Mixed logit: a fit that stops before the gradient is near zero": (
        lambda: _mixed_logit_fit(50, _GRADIENT_TOLERANCE=-1.0),
        r"may not be the maximum",
    ),
    "Mixed logit: estimates that run off": (
        lambda: _mixed_logit_fit(50, _LARGEST_ESTIMATE=0.1),
        r"do not pin down the part-worths",
    ),
    "Latent class: a fit that stops before the gradient is near zero": (
        lambda: _latent_class_fit(_GRADIENT_TOLERANCE=-1.0),
        r"may not be the maximum",
    ),
    "Latent class: a largest likelihood that one start reached": (
        lambda: _latent_class_fit(_STARTS=1),
        r"Only one of the 1 random starts reached the largest log-likelihood",
    ),
    "Latent class: a class's part-worths that the answers do not pin down": (
        lambda: _latent_class_fit(_LARGEST_ESTIMATE=0.1),
        r"do not pin down the part-worths of class 1, 2",
    ),
    "Latent class: a standard error too large to pin a class down": (
        lambda: _latent_class_fit(_inverse_information=_loose_second_class),
        r"do not pin down the part-worths of class 2:",
    ),
    "Latent class: a likelihood flat at the fit": (
        lambda: _latent_class_fit(_inverse_information=_singular),
        r"of the classes: .* The standard errors are NaN",
    ),
    # The other modules
    "Interactions: parents that are not centered and scaled": (
        lambda: interaction_terms(
            pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 10.0], "b": [5.0, 3, 8, 1, 2]}), [("a", "b")]
        ),
        r"x_log does not look centered and unit-variance scaled",
    ),
    "Robust regression: the default intervals change in 3.0": (
        lambda: robust_regression(np.arange(10.0), 2.0 * np.arange(10.0) + np.random.default_rng(7).normal(size=10)),
        r"intervals='least_squares' is deprecated",
    ),
    "Tool safety: a DEFAULT_* name is deprecated": (
        lambda: tool_safety.DEFAULT_TIMEOUT_S,
        r"tool_safety\.DEFAULT_TIMEOUT_S is deprecated",
    ),
    "Workbench: a step that gives no number for some rows": (
        lambda: Recipe(SourceFile("t.csv"), (Transform("a", "log10"),)).apply(pd.DataFrame({"a": [-1.0, 0.0, 10.0]})),
        r"^Step 1 \(Transform a with log10\) gave a missing cell in 1 of 3 rows and infinity in 1 of 3 rows",
    ),
    "Tool evaluate_design: a response left in the design matrix": (
        lambda: evaluate_design_tool(
            EvaluateDesignInput(
                design_matrix=[
                    {"A": a, "B": b, "y": y} for a, b, y in [(-1, -1, 28), (1, -1, 36), (-1, 1, 18), (1, 1, 31)]
                ]
            )
        ),
        r"^Column 'y' has 4 different values in 4 runs",
    ),
    "Univariate: a renamed key of ttest_paired's result": (
        lambda: ttest_paired(pd.Series([0.5, 0.1, 0.6, 0.2]))["z value"],
        r"ttest_paired\(\.\.\.\)\['z value'\] is deprecated",
    ),
}


@pytest.mark.parametrize("case", list(CASES))
def test_the_warning_names_the_callers_line(case: str) -> None:
    """The warning points at this file, whose line made the call, not at a line in a library."""
    call, pattern = CASES[case]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    found = [w for w in caught if re.search(pattern, str(w.message))]
    assert found, [str(w.message) for w in caught]
    assert {w.filename for w in found} == {__file__}


#: Where mutmut keeps the trampoline through which it calls each function it mutates.
_TRAMPOLINE = "/site-packages/mutmut/mutation/trampoline.py"


def _as_mutmut_calls(method: Callable) -> Callable:
    """Return ``method`` called through a frame of mutmut's trampoline, as mutmut calls a mutated function."""

    def trampoline(*args: object, **kwargs: object) -> object:
        return method(*args, **kwargs)

    code = trampoline.__code__.replace(co_filename=_TRAMPOLINE)
    return types.FunctionType(code, {"__name__": "mutmut.mutation.trampoline"}, closure=trampoline.__closure__)


def test_a_warning_under_mutation_testing_names_the_callers_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutmut's trampoline sits between a method and the library code that called it (#1092).

    Its file is outside the package, so a walk to the first frame outside the package stopped
    there, and the nightly mutation run failed before it tried a single mutant.
    """
    monkeypatch.setattr(PCA, "_fit_nipals", _as_mutmut_calls(PCA._fit_nipals))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        PCA(n_components=1, algorithm="nipals", max_iter=1).fit(X)
    found = [w for w in caught if "without converging" in str(w.message)]
    assert [w.filename for w in found] == [__file__]


def _library_module(source: str) -> dict:
    """Run ``source`` as if it were a module of process_improve, and return its namespace.

    Its file is named under tests/, which coverage leaves out: named under process_improve, coverage would look for
    a source file that does not exist, and its report would fail.
    """
    namespace = {"__name__": "process_improve._callback_case", "warnings": warnings, "user_stacklevel": user_stacklevel}
    exec(compile(textwrap.dedent(source), str(Path(__file__).with_name("_callback_case.py")), "exec"), namespace)  # noqa: S102
    return namespace


_CALLBACKS = _library_module(
    """
    import pandas as pd
    from scipy.optimize import minimize_scalar

    def objective(x):
        warnings.warn("raised inside a callback", UserWarning, stacklevel=user_stacklevel())
        return float(x) ** 2

    def minimises():
        return minimize_scalar(objective, bounds=(0.0, 1.0), method="bounded")

    def applies():
        return pd.Series([1.0, 2.0]).apply(objective)

    def calls(function):
        return function()
    """
)


@pytest.mark.parametrize("through", ["minimises", "applies"])
def test_a_warning_raised_in_a_callback_of_scipy_or_pandas_names_the_callers_line(through: str) -> None:
    """The library hands one of its functions to scipy or pandas, which call it back, and that function warns.

    The walk stopped at the first frame of scipy or pandas (#1169), so the warning named their line, and the
    tool layer, which leaves out what those packages raise, dropped it.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _CALLBACKS[through]()
    assert {w.filename for w in caught if "inside a callback" in str(w.message)} == {__file__}

    _, kept = tool_spec._call_recording_warnings(lambda _: _CALLBACKS[through](), None)
    assert [str(w.message) for w in kept] == ["raised inside a callback"]


def test_a_warning_names_scipy_when_the_caller_hands_the_library_to_scipy() -> None:
    """With nothing of the library beyond scipy's frames, the warning names the first of them, as before."""
    from scipy.optimize import minimize_scalar

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        minimize_scalar(_CALLBACKS["objective"], bounds=(0.0, 1.0), method="bounded")
    found = {Path(w.filename).parts[-3:-1] for w in caught if "inside a callback" in str(w.message)}
    assert found == {("scipy", "optimize")}


def test_the_packages_called_back_are_those_the_tool_layer_leaves_out() -> None:
    """The tool layer leaves out what these packages raise, so the walk passes over the same packages."""
    assert set(_warnings.NUMERICAL_PACKAGES) - _warnings._LIBRARY_PACKAGES == _warnings._CALLBACK_PACKAGES


def test_a_warning_raised_in_the_callers_own_function_names_that_function() -> None:
    """A caller's function that the library calls is outside the library, so the walk stops there."""

    def callers_function() -> float:
        return _CALLBACKS["objective"](1.0)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _CALLBACKS["calls"](callers_function)
    assert [(w.filename, w.lineno) for w in caught] == [(__file__, callers_function.__code__.co_firstlineno + 1)]
