# (c) Kevin Dunn, 2010-2026. MIT License.
"""Tests for the adaptive (recursive) PCA and PLS estimators.

Covers, for both estimators:

* initial-fit correctness - the kernel-initialized model reproduces the batch PCA loadings
  and the batch PLS beta coefficients on synthetic and real (LDPE) data;
* the Krzanowski subspace distance metric bounds and sign invariance;
* the injection term semantics (``gamma = 0`` recovers the plain recursive
  update; ``gamma > 0`` improves conditioning under rank-poor operation);
* numerical stability of the norm-rescaled kernel;
* drift tracking versus a frozen model;
* the infrequently-sampled response path for PLS;
* sklearn estimator conventions (``get_params`` / ``set_params`` / ``clone``).
"""

from __future__ import annotations

import pathlib
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.utils import Bunch

from process_improve.multivariate import PCA, PLS, AdaptivePCA, AdaptivePLS, MCUVScaler
from process_improve.multivariate._adaptive import (
    _kernel_pca,
    _kernel_pls,
    _subspace_distance,
)
from process_improve.multivariate._common import NotEnoughVarianceError
from process_improve.multivariate._nipals import _sign_align

DATASETS = pathlib.Path(__file__).parents[1] / "src" / "process_improve" / "datasets" / "multivariate"


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture
def synthetic_pca_data() -> pd.DataFrame:
    """Return a correlated, full-rank block for PCA initialization and streaming tests."""
    rng = np.random.default_rng(42)
    n, k, a = 250, 8, 3
    loadings = rng.standard_normal((k, a))
    scores = rng.standard_normal((n, a))
    values = scores @ loadings.T + 0.1 * rng.standard_normal((n, k))
    return pd.DataFrame(values, columns=[f"v{i}" for i in range(k)])


@pytest.fixture
def synthetic_pls_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a synthetic single-response regression block for PLS initialization tests."""
    rng = np.random.default_rng(7)
    n, k = 180, 6
    beta = rng.standard_normal((k, 1))
    X = pd.DataFrame(rng.standard_normal((n, k)), columns=[f"x{i}" for i in range(k)])
    Y = pd.DataFrame(X.to_numpy() @ beta + 0.1 * rng.standard_normal((n, 1)), columns=["y"])
    return X, Y


@pytest.fixture
def ldpe_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the real LDPE dataset (54 x 14 predictors, 5 responses).

    The first 50 rows are common-cause; the last 4 show a developing fault.
    """
    values = pd.read_csv(DATASETS / "LDPE" / "LDPE.csv", index_col=0)
    X = values.iloc[:, :14]
    Y = values.iloc[:, 14:]
    return X, Y


# --------------------------------------------------------------------------- #
# Kernel-helper unit tests
# --------------------------------------------------------------------------- #


def test_kernel_pca_matches_svd(synthetic_pca_data: pd.DataFrame) -> None:
    """``_kernel_pca`` eigenvectors match the SVD loadings of the scaled data."""
    scaled = MCUVScaler().fit_transform(synthetic_pca_data)
    Xs = scaled.to_numpy()
    loadings, eigenvalues = _kernel_pca(Xs.T @ Xs, n_components=3)
    # Batch PCA on the same scaled data (AdaptivePCA scales internally).
    batch = PCA(n_components=3).fit(scaled)
    np.testing.assert_allclose(np.abs(loadings), np.abs(batch.loadings_.to_numpy()), atol=1e-8)
    np.testing.assert_allclose(eigenvalues / (len(Xs) - 1), batch.explained_variance_, rtol=1e-8)


def test_kernel_pls_reconstructs_beta(synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """``_kernel_pls`` yields the same scaled beta as the batch NIPALS PLS."""
    X, Y = synthetic_pls_data
    xs = MCUVScaler().fit(X)
    ys = MCUVScaler().fit(Y)
    Xs = xs.transform(X).to_numpy()
    Ys = ys.transform(Y).to_numpy()
    _, _, direct, y_load, _ = _kernel_pls(Xs.T @ Xs, Xs.T @ Ys, n_components=3)
    beta_scaled = direct @ y_load.T
    beta_raw = beta_scaled * (ys.scale_.to_numpy()[np.newaxis, :] / xs.scale_.to_numpy()[:, np.newaxis])
    batch = PLS(n_components=3, scale=True).fit(X, Y)
    np.testing.assert_allclose(beta_raw, batch.beta_coefficients_.to_numpy(), atol=1e-9)


def test_kernel_pls_first_weight_with_two_responses_is_the_leading_singular_vector_of_xty() -> None:
    """With several responses, the first weight is the direction ``w`` that maximizes ``|Y'X w|``.

    That is the leading left singular vector of ``X'Y``, taken here from numpy's SVD rather than
    from the eigenproblem of ``(X'Y)'X'Y`` that ``_kernel_pls`` solves.
    """
    rng = np.random.default_rng(5)
    x = rng.standard_normal((30, 4))
    y = x @ rng.standard_normal((4, 2)) + 0.1 * rng.standard_normal((30, 2))
    x, y = x - x.mean(axis=0), y - y.mean(axis=0)
    weights, *_ = _kernel_pls(x.T @ x, x.T @ y, n_components=1)
    leading = np.linalg.svd(x.T @ y)[0][:, 0]
    np.testing.assert_allclose(weights[:, 0] * np.sign(weights[:, 0] @ leading), leading, rtol=0, atol=1e-12)


def test_sign_align_flips_only_the_columns_that_point_against_the_previous_ones() -> None:
    """A column flips when its inner product with the previous one is negative, and only then."""
    previous = np.array([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    # Inner products with ``previous``: -2 (flip), 0.5 (positive, though below 1), 0 (orthogonal), 3.
    current = np.array([[-2.0, 0.5, 0.0, 3.0], [1.0, 1.0, 7.0, -1.0]])
    np.testing.assert_array_equal(_sign_align(current, previous), [-1.0, 1.0, 1.0, 1.0])


@pytest.mark.parametrize(
    ("kernel_xx", "kernel_xy"),
    [(np.eye(2), np.zeros((2, 1))), (np.zeros((2, 2)), np.ones((2, 1)))],
    ids=["no-covariance-with-y", "no-spread-in-x"],
)
def test_kernel_pls_extracts_nothing_when_nothing_is_left(kernel_xx: np.ndarray, kernel_xy: np.ndarray) -> None:
    """With no X'Y covariance, or no X'X spread along it, no component is extracted: every output stays zero."""
    for part in _kernel_pls(kernel_xx, kernel_xy, n_components=1):
        np.testing.assert_array_equal(part, np.zeros_like(part))


# --------------------------------------------------------------------------- #
# Initial-fit correctness
# --------------------------------------------------------------------------- #


def test_adaptive_pca_initial_matches_batch(synthetic_pca_data: pd.DataFrame) -> None:
    """AdaptivePCA initializes an i=0 model identical to batch PCA on the scaled data."""
    model = AdaptivePCA(n_components=3).fit(synthetic_pca_data)
    batch = PCA(n_components=3).fit(MCUVScaler().fit_transform(synthetic_pca_data))
    np.testing.assert_allclose(np.abs(model.loadings0_), np.abs(batch.loadings_.to_numpy()), atol=1e-8)
    np.testing.assert_allclose(model.explained_variance_, batch.explained_variance_, rtol=1e-8)


def test_adaptive_pls_initial_matches_batch_ldpe(ldpe_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """AdaptivePLS initializes beta identical to the batch PLS on the real LDPE data."""
    X, Y = ldpe_data
    model = AdaptivePLS(n_components=6).fit(X, Y)
    batch = PLS(n_components=6, scale=True).fit(X, Y)
    # rtol relaxed from the assert_allclose default of 1e-7 to 1e-6: the
    # scale-relative NIPALS convergence criterion (#504) stops the batch fit
    # once successive score iterations agree to epsqrt (~1.49e-8) *relative*
    # accuracy, and the kernel-vs-NIPALS agreement on this fixture then sits
    # just past 1e-7 relative (1.07e-7 on one of 70 elements). Both solvers
    # are converged to their own criteria; 1e-6 keeps the comparison tight
    # without asserting more agreement than the stopping rule guarantees.
    np.testing.assert_allclose(
        model.beta_coefficients_.to_numpy(), batch.beta_coefficients_.to_numpy(), rtol=1e-6, atol=1e-7
    )
    # Predictions with the freshly-initialized model equal the batch predictions.
    np.testing.assert_allclose(model.predict(X).to_numpy(), batch.predictions_.to_numpy(), atol=1e-6)


def test_adaptive_pls_initial_matches_batch_synthetic(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """AdaptivePLS initializes beta to machine precision on well-conditioned synthetic data."""
    X, Y = synthetic_pls_data
    model = AdaptivePLS(n_components=3).fit(X, Y)
    batch = PLS(n_components=3, scale=True).fit(X, Y)
    np.testing.assert_allclose(model.beta_coefficients_.to_numpy(), batch.beta_coefficients_.to_numpy(), atol=1e-12)


# --------------------------------------------------------------------------- #
# Distance metric
# --------------------------------------------------------------------------- #


def test_distance_metric_bounds_and_sign_invariance() -> None:
    """The distance is A for identical spaces, 0 for orthogonal, sign-invariant."""
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    p = q[:, :3]
    assert _subspace_distance(p, p) == pytest.approx(3.0)
    # Sign flips of any column leave the metric unchanged.
    flipped = p.copy()
    flipped[:, 1] *= -1
    assert _subspace_distance(p, flipped) == pytest.approx(3.0)
    # An orthogonal complement gives zero overlap.
    other = q[:, 3:6]
    assert _subspace_distance(p, other) == pytest.approx(0.0, abs=1e-12)


def test_distance_stays_at_a_without_updates(synthetic_pca_data: pd.DataFrame) -> None:
    """With no kernel adaptation the distance stays exactly at A."""
    model = AdaptivePCA(n_components=3, forgetting_factor=0.0, gamma=0.0).fit(synthetic_pca_data)
    model.update(synthetic_pca_data.iloc[0].to_numpy())
    assert model.distance_.iloc[-1] == pytest.approx(3.0)


# --------------------------------------------------------------------------- #
# Injection term (gamma) semantics
# --------------------------------------------------------------------------- #


def test_gamma_zero_recovers_plain_recursion(synthetic_pca_data: pd.DataFrame) -> None:
    """gamma=0 makes the kernel update the plain (1-mu) X'X + mu (N-1) x x' recursion."""
    stream = synthetic_pca_data.iloc[:20]
    # Freeze the EWMA preprocessing (lambda = alpha = 0) so the scaled observation
    # is a fixed function of the raw row and the recursion is reproducible here.
    model = AdaptivePCA(
        n_components=3,
        forgetting_factor=0.1,
        gamma=0.0,
        lambda_center=0.0,
        alpha_scale=0.0,
        update_when_out_of_control=True,
    ).fit(synthetic_pca_data)
    kernel = model.XtX0_.copy()
    # The re-scale holds the nuclear norm (= trace for this PSD kernel) constant.
    norm0 = float(np.trace(kernel))
    mu = 0.1
    for _, row in stream.iterrows():
        x = np.nan_to_num((row.to_numpy() - model.mx_) / model.sx_)
        model.update(row.to_numpy())
        kernel = (1 - mu) * kernel + mu * (len(synthetic_pca_data) - 1) * np.outer(x, x)
        kernel *= norm0 / float(np.trace(kernel))
    np.testing.assert_allclose(model.XtX_, kernel, atol=1e-8)


@pytest.mark.parametrize("n_train", [30, 1000])
@pytest.mark.parametrize("cls", [AdaptivePCA, AdaptivePLS])
def test_the_kernels_forget_the_training_rows_at_the_forgetting_factor(cls: type, n_train: int) -> None:
    """After a change of the process the kernels follow C <- (1 - mu) C + mu x x', whatever N is (#1971).

    In training, columns 0 and 1 move together, and y with them; afterwards columns 2 and 3 do. The
    covariance matrices of the oracle are kept here and never re-scaled, so a row's weight in them differs a
    little from the model's: the two are compared to 20%, each over its own size. The new row entered with
    a weight of mu, not mu (N - 1): with 1000 training rows ``distance_`` read 1.000, no drift, after 200.
    """
    rng = np.random.default_rng(4)
    mu = 0.02
    factor = rng.standard_normal((n_train + 200, 1))
    X = 0.3 * rng.standard_normal((n_train + 200, 4))
    X[:n_train, :2] += factor[:n_train]
    X[n_train:, 2:] += factor[n_train:]
    y = factor + 0.1 * rng.standard_normal((n_train + 200, 1))
    # Columns 2 and 3 are noise in training, so give every column the same spread in both parts
    X[:n_train] /= X[:n_train].std(axis=0, ddof=1)
    X[n_train:] /= X[n_train:].std(axis=0, ddof=1)
    frozen = {"lambda_center": 0.0, "alpha_scale": 0.0, "update_when_out_of_control": True}
    if cls is AdaptivePLS:
        frozen |= {"lambda_center_y": 0.0, "alpha_scale_y": 0.0}
    model = cls(n_components=1, forgetting_factor=mu, gamma=0.0, **frozen)
    train, y_train = X[:n_train], y[:n_train]
    model.fit(*((train,) if cls is AdaptivePCA else (train, y_train)))
    both = np.hstack([X - train.mean(axis=0), y - y_train.mean(axis=0)])
    both /= both[:n_train].std(axis=0, ddof=1)
    covariance = both[:n_train].T @ both[:n_train] / (n_train - 1)

    def apart(kernel: np.ndarray, expected: np.ndarray) -> float:
        return float(np.linalg.norm(kernel / np.linalg.norm(kernel) - expected / np.linalg.norm(expected)))

    for i in range(n_train, n_train + 200):
        model.update(X[i], y[i])
        covariance = (1 - mu) * covariance + mu * np.outer(both[i], both[i])
        assert apart(model.XtX_, covariance[:4, :4]) < 0.2
        if cls is AdaptivePLS:
            assert apart(model.XtY_, covariance[:4, 4:]) < 0.2
    assert apart(model.XtX0_, covariance[:4, :4]) > 0.5  # the process has changed
    assert model.distance_.iloc[-1] < 0.2


def test_gamma_improves_conditioning_under_quiet_operation() -> None:
    """Under rank-poor excitation, gamma>0 keeps X'X better conditioned than gamma=0."""
    rng = np.random.default_rng(5)
    # A well-excited training block, then a "quiet" stream living in a 2-D subspace.
    n, k = 200, 6
    train = pd.DataFrame(rng.standard_normal((n, k)), columns=[f"v{i}" for i in range(k)])
    basis = rng.standard_normal((2, k))
    quiet = pd.DataFrame(
        rng.standard_normal((400, 2)) @ basis + 0.01 * rng.standard_normal((400, k)),
        columns=train.columns,
    )
    kwargs = dict(n_components=3, forgetting_factor=0.05, update_when_out_of_control=True)
    m0 = AdaptivePCA(gamma=0.0, **kwargs).fit(train)
    mg = AdaptivePCA(gamma=0.2, **kwargs).fit(train)
    for _, row in quiet.iterrows():
        m0.update(row.to_numpy())
        mg.update(row.to_numpy())
    assert np.linalg.cond(mg.XtX_) < np.linalg.cond(m0.XtX_)


# --------------------------------------------------------------------------- #
# Numerical stability
# --------------------------------------------------------------------------- #


def test_kernel_norm_stays_constant(synthetic_pca_data: pd.DataFrame) -> None:
    """The norm-rescaling holds the nuclear norm (trace) of X'X at its training value over many updates."""
    model = AdaptivePCA(n_components=3, forgetting_factor=0.1, gamma=0.1, update_when_out_of_control=True).fit(
        synthetic_pca_data
    )
    norm0 = float(np.trace(model.XtX0_))
    rng = np.random.default_rng(1)
    for _ in range(500):
        model.update(synthetic_pca_data.iloc[rng.integers(len(synthetic_pca_data))].to_numpy())
    assert float(np.trace(model.XtX_)) == pytest.approx(norm0, rel=1e-6)


# --------------------------------------------------------------------------- #
# Drift tracking
# --------------------------------------------------------------------------- #


def test_adaptive_tracks_mean_drift_where_frozen_alarms() -> None:
    """A slow drift of the operating point alarms a frozen model far more than an adaptive one.

    The stream keeps the training correlation structure but slowly moves the
    operating point along the first latent direction. An adaptive model tracks
    the moving center (and re-learns the kernel from the in-control observations),
    so it raises substantially fewer alarms than a model frozen at the training data:
    about the 10% of two charts at 95%, against more than half.
    """
    rng = np.random.default_rng(11)
    n, k, a = 300, 5, 2
    noise = 0.3
    loadings = rng.standard_normal((k, a))
    train = pd.DataFrame(
        rng.standard_normal((n, a)) @ loadings.T + noise * rng.standard_normal((n, k)),
        columns=[f"v{i}" for i in range(k)],
    )
    steps = 400
    drift = np.linspace(0, 5.0, steps)[:, None] * loadings[:, 0][None, :]
    stream = pd.DataFrame(
        rng.standard_normal((steps, a)) @ loadings.T + noise * rng.standard_normal((steps, k)) + drift,
        columns=train.columns,
    )
    adaptive = AdaptivePCA(n_components=a, forgetting_factor=0.05, gamma=0.1, lambda_center=0.25).fit(train)
    frozen = AdaptivePCA(n_components=a, forgetting_factor=0.0, gamma=0.0, lambda_center=0.0, alpha_scale=0.0)
    frozen.fit(train)
    adaptive_alarms = sum(not adaptive.update(r.to_numpy()).in_control for _, r in stream.iterrows())
    frozen_alarms = sum(not frozen.update(r.to_numpy()).in_control for _, r in stream.iterrows())
    # The frozen model raises clearly more alarms on a drift it never learns.
    assert frozen_alarms > steps // 2
    assert adaptive_alarms < 0.15 * steps


# --------------------------------------------------------------------------- #
# Alarms on a process that does not change
# --------------------------------------------------------------------------- #


def _streamed(
    cls: type, seed: int, *, n_rows: int, step: float = 0.0, response: str = "both factors", **parameters: object
) -> tuple[AdaptivePCA | AdaptivePLS, list[Bunch]]:
    """Fit to 300 rows of a two-factor process and stream 200 more; then return the model and ``n_rows`` updates.

    The loadings are [1, 1, ...] and [1, -1, 1, ...] on 8 columns, the score SDs 3 and 2 and the noise SD 1.
    ``step`` is added to the third column from the first row returned. The response follows both factors, or
    the "first factor", which leaves the second PLS component undetermined; "none" is given after the fit.
    """
    rng = np.random.default_rng(seed)
    factors = rng.standard_normal((500 + n_rows, 2)) * [3, 2]
    X = factors @ np.array([[1.0] * 8, [1.0, -1.0] * 4]) + rng.standard_normal((500 + n_rows, 8))
    X[500:, 2] += step
    y = factors[:, [0]] if response == "first factor" else factors.sum(axis=1, keepdims=True)
    y = y + 0.3 * rng.standard_normal((500 + n_rows, 1))
    model = cls(n_components=2, **parameters).fit(*((X[:300],) if cls is AdaptivePCA else (X[:300], y[:300])))
    responses = y[300:] if response != "none" else [None] * (200 + n_rows)
    return model, [model.update(row, response) for row, response in zip(X[300:], responses, strict=True)][200:]


FROZEN = {"forgetting_factor": 0.0, "lambda_center": 0.0, "alpha_scale": 0.0}


@pytest.mark.slow
@pytest.mark.parametrize(
    ("cls", "parameters", "n_streams", "by_spe", "by_t2"),
    [  # each rate with the standard deviation between streams
        (AdaptivePCA, {}, 5, (0.055, 0.011), (0.052, 0.010)),
        (AdaptivePLS, {}, 5, (0.055, 0.011), (0.052, 0.010)),
        (AdaptivePLS, {"response": "first factor"}, 40, (0.080, 0.023), (0.054, 0.009)),
        (AdaptivePLS, {"response": "none"}, 5, (0.055, 0.011), (0.051, 0.009)),
        (AdaptivePCA, {"conf_level": 0.8}, 18, (0.218, 0.023), (0.213, 0.015)),
        (AdaptivePLS, {"conf_level": 0.8}, 18, (0.219, 0.023), (0.213, 0.015)),
        (AdaptivePCA, FROZEN, 8, (0.055, 0.010), (0.047, 0.015)),
        (AdaptivePLS, FROZEN, 8, (0.055, 0.010), (0.047, 0.015)),
        # A fixed limit does not follow the model, and varies more from one fit to the next
        (AdaptivePCA, {"adaptive_spe_limit": False}, 30, (0.073, 0.030), (0.052, 0.010)),
        (AdaptivePLS, {"adaptive_spe_limit": False}, 30, (0.073, 0.030), (0.052, 0.010)),
        (AdaptivePCA, {"update_when_out_of_control": True}, 5, (0.054, 0.011), (0.051, 0.009)),
        (AdaptivePLS, {"update_when_out_of_control": True}, 5, (0.055, 0.011), (0.051, 0.010)),
    ],
)
def test_the_limits_keep_near_their_level_on_a_process_that_does_not_change(
    cls: type, parameters: dict, n_streams: int, by_spe: tuple[float, float], by_t2: tuple[float, float]
) -> None:
    """Rows 201 to 600 of an unchanged process lie beyond each limit at the rate measured, near the stated one (#1971).

    The model learned only from the rows within its own limits, so each limit was estimated from a sample with
    its tail cut off: the default model flagged a third of the rows by the SPE. The rows of a stream are judged by
    one moving limit and are not independent, so the count is not held to a binomial error. The rates and their
    spread are of 60 other streams, and the tolerance is 2.5 standard errors of the mean of the streams run here.
    There are enough of them for a rate that moves by 2 points to fail with a probability of 0.87 or more. A
    ``_LEARN_TAIL`` of 0.002 moves the case of a response that follows one factor by that much, to 6.0%, and the
    default cases by too little to be seen here: the tests of a sustained step hold the constant.
    """
    streams = [_streamed(cls, seed, n_rows=400, **parameters)[1] for seed in range(n_streams)]
    for value, limit, (rate, spread) in (
        ("spe", "spe_limit", by_spe),
        ("hotellings_t2", "hotellings_t2_limit", by_t2),
    ):
        beyond = float(np.mean([[out[value] > out[limit] for out in updates] for updates in streams]))
        assert beyond == pytest.approx(rate, abs=2.5 * spread / np.sqrt(n_streams)), value


# --------------------------------------------------------------------------- #
# A sustained fault: the price of learning from flagged rows (the table at _LEARN_TAIL)
# --------------------------------------------------------------------------- #


def _flagged(updates: list[Bunch]) -> float:
    """Return the fraction of the updates beyond a limit."""
    return float(np.mean([not out.in_control for out in updates]))


@pytest.mark.slow
@pytest.mark.parametrize(
    ("step", "first", "first_tolerance", "later", "later_tolerance"),
    [(6.0, 0.92, 0.07, 0.27, 0.065), (8.0, 1.0, 0.005, 0.95, 0.085)],
)
def test_a_sustained_step_is_flagged_first_and_then_absorbed(
    step: float, first: float, first_tolerance: float, later: float, later_tolerance: float
) -> None:
    """The fractions of rows 1-20 and 21-100 of a step that are flagged: it starts at 1.5 or 2 times the SPE limit.

    Behaviour pinned so that a change of ``_LEARN_TAIL`` is seen. The means are of 40 streams, and the tolerances
    four of their standard errors, from the spread between streams. A tenth of the constant gives 78% and 13% for
    the step of 6 and 100% and 65% for that of 8; learning only from the rows within the 95% limits, 100% (#1971).
    """
    streams = [_streamed(AdaptivePCA, seed, n_rows=100, step=step) for seed in range(40)]
    assert np.mean([_flagged(updates[:1]) for _, updates in streams]) > 0.9
    assert np.mean([_flagged(updates[:20]) for _, updates in streams]) == pytest.approx(first, abs=first_tolerance)
    assert np.mean([_flagged(updates[20:]) for _, updates in streams]) == pytest.approx(later, abs=later_tolerance)
    if step < 8:  # learned from while it was flagged, and the drift of the center shows it
        assert all(any(out.updated and not out.in_control for out in updates) for _, updates in streams)
        assert np.mean([model.center_shift_.iloc[-1] for model, _ in streams]) > 1.0


@pytest.mark.parametrize("cls", [AdaptivePCA, AdaptivePLS])
def test_a_sustained_fault_beyond_the_learning_limit_is_never_learned_from(cls: type) -> None:
    """A step of 20 noise SDs, over 4 times the 95% SPE limit, is flagged in all of its 300 rows and moves nothing."""
    model, updates = _streamed(cls, 0, n_rows=300, step=20.0)
    assert _flagged(updates) == 1.0
    assert not any(out.updated for out in updates)
    assert np.ptp(model.center_shift_.iloc[-300:]) == 0
    assert len({out.spe_limit for out in updates}) == 1  # nor does the window of the SPE limit take them


@pytest.mark.parametrize("cls", [AdaptivePCA, AdaptivePLS])
@pytest.mark.parametrize("adaptive_spe_limit", [True, False])
def test_a_flagged_row_updates_the_model_unless_it_is_far_out(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame], cls: type, adaptive_spe_limit: bool
) -> None:
    """A row is learned from up to the limits at 1 - (1 - conf_level) / 50, by hand: 0.998 for a level of 0.9.

    One row has all its size in the first score and no SPE, the other an SPE and no score. Each sits
    just within, then just beyond, the limit at 0.998, and beyond the one at 0.9 both times.
    """
    X, Y = synthetic_pls_data
    N = len(X)
    fitted = cls(n_components=2, conf_level=0.9, adaptive_spe_limit=adaptive_spe_limit)
    fitted.fit(*((X,) if cls is AdaptivePCA else (X, Y)))
    training_spe = PCA(n_components=2).fit(MCUVScaler().fit_transform(X)).spe_ if cls is AdaptivePCA else None
    if training_spe is None:
        training_spe = PLS(n_components=2).fit(X, Y).spe_
    training_spe = training_spe.iloc[:, -1].to_numpy()
    if adaptive_spe_limit:
        training_spe = training_spe[-200:]  # the window
    t2_limit = 2 * (N - 1) * (N + 1) / (N * (N - 2)) * stats.f.ppf(0.998, 2, N - 2)
    along_score = fitted._loadings[:, 0] * fitted.scaling_factor_for_scores_.iloc[0] * np.sqrt(t2_limit)
    direct = fitted._loadings if cls is AdaptivePCA else fitted._direct
    unscored = np.linalg.svd(direct.T)[2][-1] * _spe_limit_by_hand(training_spe, 0.998)
    for scaled in (along_score, unscored):
        for size, learned in ((0.999, True), (1.001, False)):
            model = pickle.loads(pickle.dumps(fitted))  # noqa: S301
            window = len(model._spe_buffer)
            last = list(model._spe_buffer)[-1]
            out = model.update(model.mx_ + model.sx_ * scaled * size)
            assert not out.in_control
            assert out.updated is learned
            assert len(model._spe_buffer) == window or learned
            assert (model._spe_buffer[-1] == last) is not learned


@pytest.mark.parametrize("cls", [AdaptivePCA, AdaptivePLS])
def test_a_model_pickled_before_the_wider_limits_learns_up_to_them(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame], cls: type
) -> None:
    """A model pickled before #1971 gets the T2 limit it learns up to, and its training SPE limit for the SPE."""
    X, Y = synthetic_pls_data
    model = cls(n_components=2).fit(*((X,) if cls is AdaptivePCA else (X, Y)))
    expected = model._t2_learn_limit
    del model._t2_learn_limit, model._spe_learn_limit_0
    if cls is AdaptivePLS:  # the X'X of the rows with a response was not kept either
        del model._XtX_at_responses
    restored = pickle.loads(pickle.dumps(model))  # noqa: S301
    assert restored._t2_learn_limit == expected
    assert restored._spe_learn_limit_0 == model._spe_limit_0
    model = cls(n_components=2).fit(*((X,) if cls is AdaptivePCA else (X, Y)))
    row, response = X.iloc[0].to_numpy(), Y.iloc[0].to_numpy()
    assert restored.update(row, response).spe == model.update(row, response).spe
    np.testing.assert_array_equal(restored._loadings, model._loadings)


# --------------------------------------------------------------------------- #
# Streaming interface / infrequent-Y
# --------------------------------------------------------------------------- #


def test_partial_fit_accumulates_history(synthetic_pca_data: pd.DataFrame) -> None:
    """partial_fit records one history row per streamed observation."""
    train = synthetic_pca_data.iloc[:150]
    stream = synthetic_pca_data.iloc[150:]
    model = AdaptivePCA(n_components=3).fit(train)
    model.partial_fit(stream)
    assert model.scores_.shape == (len(stream), 3)
    assert model.spe_.shape[0] == len(stream)
    assert model.hotellings_t2_.shape[0] == len(stream)
    assert len(model.distance_) == len(stream)


def test_adaptive_pls_infrequent_y(synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """The X-space adapts every step; the regression only when a response arrives."""
    X, Y = synthetic_pls_data
    model = AdaptivePLS(n_components=3, forgetting_factor=0.05, gamma=0.1).fit(X, Y)
    xty_initial = model.XtY_.copy()
    rng = np.random.default_rng(2)
    n_x_only = 0
    for i in range(60):
        row = X.iloc[rng.integers(len(X))].to_numpy()
        if i % 10 == 0:
            model.update(row, y_row=Y.iloc[i % len(Y)].to_numpy())
        else:
            before = model.XtY_.copy()
            model.update(row, y_row=None)
            # X'Y untouched by an X-only observation.
            np.testing.assert_array_equal(model.XtY_, before)
            n_x_only += 1
    assert n_x_only > 0
    # X'Y did change at the lab points.
    assert not np.allclose(model.XtY_, xty_initial)
    assert model.predictions_.shape[0] == 60


def test_a_row_without_a_response_holds_the_regression_and_moves_the_loadings(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Rows without a response hold W, R and beta; P and the score spread are read from the X'X of every row.

    P is then the least-squares loading of the moved X'X on the scores X R, by hand (#1971). At the next
    response the regression is the kernel PLS of X'Y and the X'X of the rows with a response alone.
    """
    X, Y = synthetic_pls_data
    frozen = {"lambda_center": 0.0, "alpha_scale": 0.0, "lambda_center_y": 0.0, "alpha_scale_y": 0.0}
    mu, n = 0.05, len(X)
    model = AdaptivePLS(n_components=2, forgetting_factor=mu, gamma=0.0, update_when_out_of_control=True, **frozen)
    model.fit(X, Y)
    xs, ys = ((frame - frame.mean()) / frame.std() for frame in (X, Y))
    xs, ys = xs.to_numpy(), ys.to_numpy()
    kernel_xx, kernel_xy = xs.T @ xs, xs.T @ ys
    held = [part.copy() for part in (model._weights, model._direct, model._beta_scaled)]
    trained = model._loadings.copy()

    def mixed(kernel: np.ndarray, new: np.ndarray) -> np.ndarray:
        return (1 - mu) * kernel + mu * (n - 1) * new

    total = np.trace(kernel_xx)

    every_row = kernel_xx
    for i in range(3):
        model.update(X.iloc[i].to_numpy())
        every_row = mixed(every_row, np.outer(xs[i], xs[i]))
        every_row *= total / np.trace(every_row)
    for part, before in zip((model._weights, model._direct, model._beta_scaled), held, strict=True):
        np.testing.assert_allclose(part, before, rtol=1e-10)
    scores_ssq = held[1].T @ every_row @ held[1]
    np.testing.assert_allclose(model._loadings, every_row @ held[1] @ np.linalg.inv(scores_ssq), rtol=1e-8)
    assert not np.allclose(model._loadings, trained, rtol=1e-3)
    np.testing.assert_allclose(model.explained_variance_, np.diag(scores_ssq) / (n - 1), rtol=1e-10)

    model.update(X.iloc[3].to_numpy(), Y.iloc[3].to_numpy())
    with_response, kernel_xy = mixed(kernel_xx, np.outer(xs[3], xs[3])), mixed(kernel_xy, np.outer(xs[3], ys[3]))
    rescale = total / np.trace(with_response)
    _, _, direct, y_loadings, _ = _kernel_pls(with_response * rescale, kernel_xy * rescale, 2)
    np.testing.assert_allclose(model._beta_scaled, direct @ y_loadings.T, rtol=1e-8, atol=1e-10)


@pytest.mark.slow
def test_a_rare_response_costs_the_soft_sensor_little() -> None:
    """With one response in ten rows of an unchanged process, the prediction error stays near a frozen model's (#1971).

    Read from an X'X that had moved on and an X'Y that had not, the regression's error was twice as large.
    """
    ratios = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        loadings = rng.standard_normal((3, 30))
        factors = rng.standard_normal((900, 3)) * [3, 2, 1.5]
        X = factors @ loadings + rng.standard_normal((900, 30))
        y = factors.sum(axis=1, keepdims=True) + 0.5 * rng.standard_normal((900, 1))
        errors = []
        for forgetting_factor in (0.02, 0.0):
            model = AdaptivePLS(n_components=3, forgetting_factor=forgetting_factor).fit(X[:500], y[:500])
            for i in range(500, 900):
                model.update(X[i], y[i] if i % 10 == 0 else None)
            errors.append(np.std(model.predictions_.to_numpy()[100:] - y[600:]))
        ratios.append(errors[0] / errors[1])
    assert np.mean(ratios) < 1.25


@pytest.mark.slow
def test_adaptive_pls_predicts_a_steady_process_as_the_textbook_update_does() -> None:
    """With a response in every row the error is within 1% of an exponentially weighted kernel PLS, kept here.

    X'Y was re-scaled to its own training norm at each row, apart from X'X, which scaled the regression by the
    chance size of the last covariance: on these streams the error was 11% above the oracle's (#1971).
    """
    mu, n = 0.02, 300
    errors = {"adaptive": [], "textbook": []}
    for seed in range(4):
        rng = np.random.default_rng(seed)
        factors = rng.standard_normal((n + 500, 3)) * [3, 2, 1.5]
        X = factors @ rng.standard_normal((3, 20)) + rng.standard_normal((n + 500, 20))
        y = factors.sum(axis=1, keepdims=True) + 0.5 * rng.standard_normal((n + 500, 1))
        still = {"lambda_center": 0.0, "alpha_scale": 0.0, "lambda_center_y": 0.0, "alpha_scale_y": 0.0}
        model = AdaptivePLS(n_components=3, gamma=0.0, update_when_out_of_control=True, **still).fit(X[:n], y[:n])
        model.partial_fit(X[n:], y[n:])
        errors["adaptive"].append(model.predictions_.to_numpy()[100:] - y[n + 100 :])

        both = np.hstack([X, y])
        centre, scale = both[:n].mean(axis=0), both[:n].std(axis=0, ddof=1)
        both = (both - centre) / scale
        covariance = both[:n].T @ both[:n] / (n - 1)
        predictions = []
        for row in both[n:]:
            _, _, direct, y_loadings, _ = _kernel_pls(covariance[:20, :20], covariance[:20, 20:], 3)
            predictions.append(row[:20] @ direct @ y_loadings.T * scale[20] + centre[20])
            covariance = (1 - mu) * covariance + mu * np.outer(row, row)
        errors["textbook"].append(np.array(predictions)[100:] - y[n + 100 :])
    adaptive, textbook = (float(np.sqrt(np.mean(np.square(error)))) for error in errors.values())
    assert adaptive == pytest.approx(textbook, rel=0.01)


@pytest.mark.parametrize("gain", [0.3, 2.0])
def test_adaptive_pls_learns_a_changed_gain(gain: float) -> None:
    """The response's gain on the inputs changes; the predictions follow it, with a slope near 1 on the truth.

    With X'Y held at its training norm the size of the relation could not change: the slope was 3.9 for a gain
    of 0.3 and 0.57 for a gain of 2 (#1971). The center and scale of the response stay, so the kernels alone learn it.
    """
    rng = np.random.default_rng(3)
    factors = rng.standard_normal((800, 2)) * [3, 2]
    X = factors @ rng.standard_normal((2, 8)) + rng.standard_normal((800, 8))
    truth = factors.sum(axis=1, keepdims=True)
    truth[300:] *= gain
    y = truth + 0.5 * rng.standard_normal((800, 1))
    model = AdaptivePLS(n_components=2, gamma=0.0, lambda_center_y=0.0, alpha_scale_y=0.0).fit(X[:300], y[:300])
    model.partial_fit(X[300:], y[300:])
    slope = np.polyfit(truth[600:, 0], model.predictions_.to_numpy()[300:, 0], 1)[0]
    assert slope == pytest.approx(1.0, abs=0.15)


def test_out_of_control_does_not_update_by_default(synthetic_pca_data: pd.DataFrame) -> None:
    """A wild observation is flagged and, by default, does not move the model."""
    model = AdaptivePCA(n_components=3, forgetting_factor=0.1, gamma=0.1).fit(synthetic_pca_data)
    kernel_before = model.XtX_.copy()
    wild = synthetic_pca_data.iloc[0].to_numpy() + 50.0
    out = model.update(wild)
    assert not out.in_control
    assert not out.updated
    np.testing.assert_array_equal(model.XtX_, kernel_before)


# --------------------------------------------------------------------------- #
# sklearn conventions
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("estimator", [AdaptivePCA(2), AdaptivePLS(2)])
def test_get_set_params_roundtrip(estimator: AdaptivePCA | AdaptivePLS) -> None:
    """get_params / set_params / clone behave per the sklearn contract."""
    params = estimator.get_params()
    assert params["n_components"] == 2
    estimator.set_params(gamma=0.33, forgetting_factor=0.07)
    assert estimator.get_params()["gamma"] == 0.33
    fresh = clone(estimator)
    assert fresh.get_params()["gamma"] == 0.33
    assert fresh.get_params()["forgetting_factor"] == 0.07


def test_invalid_parameters_raise(synthetic_pca_data: pd.DataFrame) -> None:
    """Out-of-range tuning constants are rejected at fit time."""
    with pytest.raises(ValueError, match="forgetting_factor"):
        AdaptivePCA(n_components=2, forgetting_factor=1.5).fit(synthetic_pca_data)
    with pytest.raises(ValueError, match="gamma"):
        AdaptivePCA(n_components=2, gamma=-0.1).fit(synthetic_pca_data)
    with pytest.raises(ValueError, match="lambda_center"):
        AdaptivePCA(n_components=2, lambda_center=2.0).fit(synthetic_pca_data)


# --------------------------------------------------------------------------- #
# transform / predict / property views
# --------------------------------------------------------------------------- #


def test_transform_and_predict_match_initial(synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """Predict and transform on the freshly-initialized model equal the batch model."""
    X, Y = synthetic_pls_data
    ad = AdaptivePLS(n_components=3).fit(X, Y)
    batch = PLS(n_components=3, scale=True).fit(X, Y)
    np.testing.assert_allclose(ad.predict(X).to_numpy(), batch.predictions_.to_numpy(), atol=1e-9)
    # Scores line up with the batch X-scores up to a per-component sign.
    np.testing.assert_allclose(np.abs(ad.transform(X).to_numpy()), np.abs(batch.scores_.to_numpy()), atol=1e-7)


def test_pca_transform_shape(synthetic_pca_data: pd.DataFrame) -> None:
    """AdaptivePCA.transform returns one score row per input row."""
    ad = AdaptivePCA(n_components=3).fit(synthetic_pca_data)
    scores = ad.transform(synthetic_pca_data.iloc[:10])
    assert scores.shape == (10, 3)


def test_property_views_have_expected_shapes(ldpe_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """The current-parameter DataFrame views carry the right labels and shapes."""
    X, Y = ldpe_data
    ad = AdaptivePLS(n_components=4).fit(X, Y)
    assert ad.x_weights_.shape == (14, 4)
    assert ad.x_loadings_.shape == (14, 4)
    assert ad.direct_weights_.shape == (14, 4)
    assert ad.beta_coefficients_.shape == (14, 5)
    assert list(ad.beta_coefficients_.columns) == list(Y.columns)
    pca = AdaptivePCA(n_components=2).fit(X)
    assert pca.loadings_.shape == (14, 2)


def test_missing_data_projection_is_finite(synthetic_pca_data: pd.DataFrame) -> None:
    """A partially-missing observation projects through single-component projection."""
    ad = AdaptivePCA(n_components=3).fit(synthetic_pca_data)
    row = synthetic_pca_data.iloc[0].to_numpy().copy()
    row[1] = np.nan
    row[4] = np.nan
    out = ad.update(row)
    assert np.all(np.isfinite(out.scores))
    assert np.isfinite(out.spe)
    assert np.isfinite(out.hotellings_t2)


def test_all_missing_row_is_skipped(synthetic_pca_data: pd.DataFrame) -> None:
    """An all-missing observation never updates the model and is out of control."""
    ad = AdaptivePCA(n_components=3, update_when_out_of_control=True).fit(synthetic_pca_data)
    kernel_before = ad.XtX_.copy()
    out = ad.update(np.full(synthetic_pca_data.shape[1], np.nan))
    assert not out.in_control
    assert not out.updated
    np.testing.assert_array_equal(ad.XtX_, kernel_before)


def test_partial_fit_pls_with_response(synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """partial_fit threads a matching Y block and records a prediction per row."""
    X, Y = synthetic_pls_data
    ad = AdaptivePLS(n_components=3, forgetting_factor=0.02).fit(X.iloc[:100], Y.iloc[:100])
    ad.partial_fit(X.iloc[100:], Y.iloc[100:])
    assert ad.predictions_.shape[0] == len(X) - 100
    assert ad.scores_.shape == (len(X) - 100, 3)


def test_envelope_tracking_reduces_drift_bias() -> None:
    """With continuous tracking, a soft-sensor's prediction bias stays small under drift.

    A single-response regression whose input distribution slowly shifts induces a
    growing prediction bias in a frozen model. An adaptive model that tracks the
    operating envelope keeps the late-period bias far smaller.
    """
    rng = np.random.default_rng(19)
    k = 5
    beta = rng.standard_normal((k, 1))

    def make_block(n: int, shift: float) -> tuple[pd.DataFrame, pd.DataFrame]:
        base = rng.standard_normal((n, k)) + shift
        X = pd.DataFrame(base, columns=[f"x{i}" for i in range(k)])
        y = X.to_numpy() @ beta + 0.1 * rng.standard_normal((n, 1))
        return X, pd.DataFrame(y, columns=["y"])

    X0, Y0 = make_block(200, shift=0.0)
    frozen = AdaptivePLS(n_components=3, forgetting_factor=0.0, gamma=0.0, lambda_center=0.0).fit(X0, Y0)
    adaptive = AdaptivePLS(
        n_components=3,
        forgetting_factor=0.01,
        gamma=0.1,
        lambda_center=0.03,
        alpha_scale=0.02,
        lambda_center_y=0.05,
        update_when_out_of_control=True,
    ).fit(X0, Y0)

    frozen_err, adaptive_err = [], []
    for step in range(300):
        Xb, Yb = make_block(1, shift=3.0 * step / 300)  # slowly drift the operating point
        x = Xb.iloc[0].to_numpy()
        y_true = float(Yb.iloc[0, 0])
        frozen_err.append(float(frozen.update(x, y_row=np.array([y_true])).prediction[0]) - y_true)
        adaptive_err.append(float(adaptive.update(x, y_row=np.array([y_true])).prediction[0]) - y_true)

    late = slice(200, None)
    assert abs(np.mean(adaptive_err[late])) < abs(np.mean(frozen_err[late]))


# --------------------------------------------------------------------------- #
# Adaptation diagnostics (preprocessing vs kernel channels, state drift)
# --------------------------------------------------------------------------- #


def test_prediction_channels_sum_to_adaptive(synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """Check static + preprocessing + kernel == adaptive == the streamed prediction."""
    X, Y = synthetic_pls_data
    model = AdaptivePLS(
        n_components=3,
        forgetting_factor=0.05,
        gamma=0.1,
        lambda_center=0.03,
        alpha_scale=0.02,
        lambda_center_y=0.05,
        update_when_out_of_control=True,
    ).fit(X.iloc[:90], Y.iloc[:90])
    model.partial_fit(X.iloc[90:], Y.iloc[90:])
    ch = model.prediction_channels_
    np.testing.assert_allclose(ch["adaptive"], ch["static"] + ch["preprocessing"] + ch["kernel"], atol=1e-9)
    np.testing.assert_allclose(ch["adaptive"].to_numpy(), model.predictions_.to_numpy().ravel(), atol=1e-9)


def test_decompose_prediction_matches_predict(synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """The snapshot decomposition's adaptive column equals predict() on the same rows."""
    X, Y = synthetic_pls_data
    model = AdaptivePLS(n_components=3, forgetting_factor=0.05, gamma=0.1, update_when_out_of_control=True).fit(
        X.iloc[:90], Y.iloc[:90]
    )
    model.partial_fit(X.iloc[90:], Y.iloc[90:])
    probe = X.iloc[:5]
    decomposed = model.decompose_prediction(probe)
    np.testing.assert_allclose(decomposed["adaptive"].to_numpy(), model.predict(probe).to_numpy().ravel(), atol=1e-9)


def test_every_channel_projects_a_row_with_missing_values(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """A row with missing values is scored by single-component projection in every channel, as predict scores it.

    So the adaptive channel is the prediction, streamed and as a snapshot (#1081). The static channel is what
    the training model predicts; with the kernels held, only the center moves, so the kernel channel is 0.
    """
    X, Y = synthetic_pls_data
    gappy = X.iloc[90:].copy()
    gappy.iloc[::3, 1] = np.nan
    gappy.iloc[1::5, [0, 4]] = np.nan
    rates = {"lambda_center": 0.05, "alpha_scale": 0.02, "update_when_out_of_control": True}
    model = AdaptivePLS(n_components=3, forgetting_factor=0.05, **rates).fit(X.iloc[:90], Y.iloc[:90])
    model.partial_fit(gappy, Y.iloc[90:])
    np.testing.assert_allclose(model.prediction_channels_["adaptive"], model.predictions_["y"], rtol=1e-12)
    channels = model.decompose_prediction(gappy)
    np.testing.assert_allclose(channels["adaptive"], model.predict(gappy)["y"], rtol=1e-12)
    training = AdaptivePLS(n_components=3).fit(X.iloc[:90], Y.iloc[:90])
    np.testing.assert_allclose(channels["static"], training.predict(gappy)["y"], rtol=1e-12)

    held = AdaptivePLS(n_components=3, forgetting_factor=0.0, gamma=0.0, **rates).fit(X.iloc[:90], Y.iloc[:90])
    held.partial_fit(gappy, Y.iloc[90:])
    assert float(held.center_shift_.iloc[-1]) > 0.1
    np.testing.assert_allclose(held.decompose_prediction(gappy)["kernel"], 0.0, atol=1e-12)


def test_frozen_model_has_zero_drift_and_channels(synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """With all forgetting factors and gamma at zero, nothing drifts and both channels are zero."""
    X, Y = synthetic_pls_data
    model = AdaptivePLS(
        n_components=3,
        forgetting_factor=0.0,
        gamma=0.0,
        lambda_center=0.0,
        alpha_scale=0.0,
        lambda_center_y=0.0,
        alpha_scale_y=0.0,
        update_when_out_of_control=True,
    ).fit(X.iloc[:90], Y.iloc[:90])
    model.partial_fit(X.iloc[90:], Y.iloc[90:])
    assert float(model.center_shift_.abs().max()) == pytest.approx(0.0, abs=1e-9)
    assert float(model.scale_shift_.abs().max()) == pytest.approx(0.0, abs=1e-9)
    assert float(model.beta_shift_.abs().max()) == pytest.approx(0.0, abs=1e-9)
    ch = model.prediction_channels_
    assert float(ch["preprocessing"].abs().max()) == pytest.approx(0.0, abs=1e-9)
    assert float(ch["kernel"].abs().max()) == pytest.approx(0.0, abs=1e-9)


def test_center_shift_grows_under_drift() -> None:
    """A drifting operating point makes center_shift_ increase from ~0."""
    rng = np.random.default_rng(3)
    n, k = 150, 5
    base = pd.DataFrame(rng.standard_normal((n, k)), columns=[f"v{i}" for i in range(k)])
    model = AdaptivePCA(
        n_components=2,
        forgetting_factor=0.05,
        gamma=0.1,
        lambda_center=0.05,
        alpha_scale=0.02,
        update_when_out_of_control=True,
    ).fit(base)
    for step in range(200):
        row = rng.standard_normal(k) + 4.0 * step / 200  # slide the operating point
        model.update(row)
    cs = model.center_shift_
    assert float(cs.iloc[0]) < 0.5
    assert float(cs.iloc[-1]) > float(cs.iloc[0]) + 1.0


def test_injection_and_kernel_norm_zero_when_not_updating(synthetic_pca_data: pd.DataFrame) -> None:
    """Observations that do not update the model record zero injection / kernel-update norm."""
    model = AdaptivePCA(n_components=3, forgetting_factor=0.05, gamma=0.1, update_when_out_of_control=False).fit(
        synthetic_pca_data
    )
    # A wildly out-of-control row: not learned from, so its diagnostics are zero.
    model.update(synthetic_pca_data.iloc[0].to_numpy() + 50.0)
    assert float(model.injection_ratio_.iloc[-1]) == 0.0
    assert float(model.kernel_update_norm_.iloc[-1]) == 0.0


def test_adaptation_plot_builds(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame], synthetic_pca_data: pd.DataFrame
) -> None:
    """adaptation_plot returns a Plotly figure with the channels panel only for PLS."""
    X, Y = synthetic_pls_data
    pls = AdaptivePLS(n_components=3, forgetting_factor=0.05, update_when_out_of_control=True).fit(
        X.iloc[:90], Y.iloc[:90]
    )
    pls.partial_fit(X.iloc[90:], Y.iloc[90:])
    fig = pls.adaptation_plot()
    assert len(fig.data) == 7  # 3 channel + 2 preprocessing + 2 kernel traces

    pca = AdaptivePCA(n_components=2, forgetting_factor=0.05, update_when_out_of_control=True).fit(synthetic_pca_data)
    pca.partial_fit(synthetic_pca_data)
    fig_pca = pca.adaptation_plot()
    assert len(fig_pca.data) == 3  # 2 preprocessing + 1 kernel trace (no channels)


def test_adaptive_models_expose_hotellings_t2_limit(
    synthetic_pca_data: pd.DataFrame, synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    """The inherited limit method needs ``n_components_``; both adaptive fits must set it.

    Regression test for #542: ``hotellings_t2_limit`` raised ``AttributeError`` on a
    fitted ``AdaptivePLS`` because ``fit`` stored the count only in ``n_components``.
    The value must also agree with the limit the ``update`` Bunch reports.
    """
    pca = AdaptivePCA(n_components=2).fit(synthetic_pca_data)
    assert pca.n_components_ == 2
    limit_pca = float(pca.hotellings_t2_limit(conf_level=0.99))
    assert np.isfinite(limit_pca)
    assert limit_pca > 0

    X, Y = synthetic_pls_data
    pls = AdaptivePLS(n_components=2, forgetting_factor=0, lambda_center=0, alpha_scale=0, conf_level=0.99).fit(X, Y)
    assert pls.n_components_ == 2
    limit_pls = float(pls.hotellings_t2_limit(conf_level=0.99))
    probe = pls.update(X.iloc[0].to_numpy())
    assert limit_pls == pytest.approx(float(probe.hotellings_t2_limit))


# --------------------------------------------------------------------------- #
# Guards shared by both estimators, and the paths beside them
# --------------------------------------------------------------------------- #


def _fit_either(
    cls: type[AdaptivePCA | AdaptivePLS], X: pd.DataFrame, Y: pd.DataFrame, **params: object
) -> AdaptivePCA | AdaptivePLS:
    """Fit either estimator on the same data: AdaptivePCA takes no Y."""
    model = cls(n_components=2, **params)
    return model.fit(X) if cls is AdaptivePCA else model.fit(X, Y)


@pytest.mark.parametrize("cls", [AdaptivePCA, AdaptivePLS])
@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"forgetting_factor": 1.5}, r"^forgetting_factor must lie in \[0, 1\]; got 1\.5\.$"),
        ({"gamma": -0.1}, r"^gamma must lie in \[0, 1\]; got -0\.1\.$"),
    ],
    ids=["forgetting-factor-above-1", "gamma-below-0"],
)
def test_both_estimators_refuse_tuning_constants_outside_0_1(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame], cls: type, params: dict, message: str
) -> None:
    """The forgetting factor and the injection weight are fractions, checked at fit time."""
    X, Y = synthetic_pls_data
    with pytest.raises(ValueError, match=message):
        _fit_either(cls, X, Y, **params)


@pytest.mark.parametrize("cls", [AdaptivePCA, AdaptivePLS])
def test_an_update_that_empties_the_kernel_leaves_it_at_zero(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame], cls: type
) -> None:
    """With a forgetting factor of 1 an observation at the center empties the kernel.

    The kernel is then left at zero rather than rescaled by its zero norm, so the model
    stays finite.
    """
    X, Y = synthetic_pls_data
    model = _fit_either(cls, X, Y, forgetting_factor=1.0, update_when_out_of_control=True)
    centre = (model.mx_.copy(),) if cls is AdaptivePCA else (model.mx_.copy(), model.my_.copy())
    assert model.update(*centre).updated
    np.testing.assert_array_equal(model.XtX_, np.zeros_like(model.XtX_))
    if cls is AdaptivePLS:
        np.testing.assert_array_equal(model.XtY_, np.zeros_like(model.XtY_))
    assert np.isfinite(model.x_loadings_ if cls is AdaptivePLS else model.loadings_).all(axis=None)


def test_a_fixed_spe_limit_stays_at_the_training_limit(synthetic_pca_data: pd.DataFrame) -> None:
    """adaptive_spe_limit=False keeps the training limit; the default refits it as rows stream in."""
    training, stream = synthetic_pca_data.iloc[:200], synthetic_pca_data.iloc[200:].to_numpy()
    fixed = AdaptivePCA(n_components=3, forgetting_factor=0.05, adaptive_spe_limit=False).fit(training)
    rolling = AdaptivePCA(n_components=3, forgetting_factor=0.05).fit(training)

    fixed_limits = {fixed.update(row).spe_limit for row in stream}
    rolling_limits = {rolling.update(row).spe_limit for row in stream}
    assert len(fixed_limits) == 1
    assert len(rolling_limits) > 1


def test_pls_missing_data_projection_is_finite(synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """A partially missing observation projects, and predicts, through single-component projection."""
    X, Y = synthetic_pls_data
    model = AdaptivePLS(n_components=3).fit(X, Y)
    row = X.iloc[0].to_numpy().copy()
    row[1] = np.nan
    out = model.update(row)
    assert np.all(np.isfinite(out.scores))
    assert np.all(np.isfinite(out.prediction))
    assert np.isfinite(out.spe)
    assert np.isfinite(out.hotellings_t2)


def test_a_missing_response_is_treated_as_no_response(synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """A NaN in y_row holds the regression side, exactly as passing no response does; None is NaN, in x_row too."""
    X, Y = synthetic_pls_data
    with_nan = AdaptivePLS(n_components=2, forgetting_factor=0.05).fit(X, Y)
    without = AdaptivePLS(n_components=2, forgetting_factor=0.05).fit(X, Y)
    row = X.iloc[3].to_numpy()
    assert with_nan.update(row, y_row=[np.nan]).updated
    assert without.update(row).updated
    for attribute in ("XtX_", "XtY_", "my_", "sy_"):
        np.testing.assert_array_equal(getattr(with_nan, attribute), getattr(without, attribute))

    with_none, nan_x = (AdaptivePLS(n_components=2, forgetting_factor=0.05).fit(X, Y) for _ in range(2))
    assert with_none.update([*row[:-1], None], y_row=[None]).updated
    assert nan_x.update([*row[:-1], np.nan]).updated
    for attribute in ("XtX_", "XtY_", "my_", "sy_", "mx_", "sx_"):
        np.testing.assert_array_equal(getattr(with_none, attribute), getattr(nan_x, attribute))


def test_prediction_channels_for_several_responses(ldpe_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """With several responses the channels are keyed by (target, channel), and still add up per target."""
    X, Y = ldpe_data
    model = AdaptivePLS(n_components=3, forgetting_factor=0.05, update_when_out_of_control=True).fit(
        X.iloc[:40], Y.iloc[:40]
    )
    model.partial_fit(X.iloc[40:], Y.iloc[40:])
    channels = model.prediction_channels_
    assert channels.columns.names == ["target", "channel"]
    assert list(channels.columns.get_level_values("target").unique()) == list(Y.columns)
    for target in Y.columns:
        parts = channels[target]
        np.testing.assert_allclose(
            parts["adaptive"], parts["static"] + parts["preprocessing"] + parts["kernel"], atol=1e-9
        )
        np.testing.assert_allclose(parts["adaptive"].to_numpy(), model.predictions_[target].to_numpy(), atol=1e-9)


def test_adaptation_plot_blanks_the_channels_outside_valid(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Rows marked invalid are left out of the channel traces, and only those rows."""
    X, Y = synthetic_pls_data
    model = AdaptivePLS(n_components=3, forgetting_factor=0.05, update_when_out_of_control=True).fit(
        X.iloc[:90], Y.iloc[:90]
    )
    model.partial_fit(X.iloc[90:], Y.iloc[90:])
    valid = np.ones(90, dtype=bool)
    valid[:10] = False
    fig = model.adaptation_plot(valid=valid)
    for trace in fig.data[:3]:  # preprocessing, kernel and their total
        values = np.asarray(trace.y, dtype=float)
        assert np.isnan(values[:10]).all(), trace.name
        assert np.isfinite(values[10:]).all(), trace.name


# --------------------------------------------------------------------------- #
# The moving center and scale
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("cls", [AdaptivePCA, AdaptivePLS])
def test_a_missing_value_moves_neither_its_centre_nor_its_scale(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame], cls: type
) -> None:
    """Every other tag takes one EWMA step, by hand: s = sqrt((1 - alpha) s^2 + alpha (x - m)^2), m += lambda (x - m).

    The missing tag keeps its center and scale (#1029). They used to become NaN, and stayed
    NaN, so the tag was treated as missing in every later observation.
    """
    X, Y = synthetic_pls_data
    model = _fit_either(cls, X, Y, lambda_center=0.25, alpha_scale=0.5, update_when_out_of_control=True)
    centre, scale = model.mx_.copy(), model.sx_.copy()
    row = X.iloc[0].to_numpy().copy()
    row[1] = np.nan
    assert model.update(row).updated
    expected_scale = np.sqrt(0.5 * scale**2 + 0.5 * (row - centre) ** 2)
    expected_centre = 0.75 * centre + 0.25 * row
    expected_scale[1], expected_centre[1] = scale[1], centre[1]
    np.testing.assert_allclose(model.sx_, expected_scale, rtol=1e-15)
    np.testing.assert_allclose(model.mx_, expected_centre, rtol=1e-15)


@pytest.mark.parametrize("cls", [AdaptivePCA, AdaptivePLS])
def test_a_scale_is_set_to_1_only_when_it_is_0(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame], cls: type
) -> None:
    """With a scale factor of 1 each new scale is the tag's deviation from the center, in any units.

    A deviation of 0 has no spread to divide by, and its scale is 1, as MCUVScaler scales a
    column of equal values. One of 1e-12 is kept: the scale used to be set to 1 below 1.5e-8,
    which took a tag in small units for a constant one (#1029).
    """
    X, Y = synthetic_pls_data
    params = {"alpha_scale": 1.0} if cls is AdaptivePCA else {"alpha_scale": 1.0, "alpha_scale_y": 1.0}
    model = _fit_either(cls, X, Y, update_when_out_of_control=True, **params)
    centre = model.mx_.copy()
    row = centre + np.r_[0.0, 1e-12, -0.5, np.zeros(X.shape[1] - 3)]
    deviation = np.abs(row - centre)  # 1e-12 and 0.5 to rounding, 0 exactly
    if cls is AdaptivePCA:
        model.update(row)
    else:
        y_centre = model.my_.copy()
        model.update(row, y_row=y_centre + 1e-12)
        np.testing.assert_allclose(model.sy_, np.abs(y_centre + 1e-12 - y_centre), rtol=1e-15)
    np.testing.assert_allclose(model.sx_, np.where(deviation > 0, deviation, 1.0), rtol=1e-15)
    assert model.sx_[0] == 1.0


@pytest.mark.parametrize("cls", [AdaptivePCA, AdaptivePLS])
def test_a_tag_in_small_units_adapts_as_it_does_in_large_ones(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame], cls: type
) -> None:
    """Scaled by its moving sd, a tag 1e9 times smaller streams to the same scores and statistics.

    Its sd, near 1e-9, was below the 1.5e-8 that was taken for a scale collapsed to zero, so
    after the first update it was divided by 1 and dropped out of the model (#1029); so was
    the response of AdaptivePLS.
    """
    X, Y = synthetic_pls_data
    small_x, small_y = X.assign(x0=X["x0"] * 1e-9), Y * 1e-9
    params = {"forgetting_factor": 0.05, "alpha_scale": 0.05, "update_when_out_of_control": True}
    reference = _fit_either(cls, X.iloc[:90], Y.iloc[:90], **params)
    small = _fit_either(cls, small_x.iloc[:90], small_y.iloc[:90], **params)
    reference.partial_fit(X.iloc[90:], None if cls is AdaptivePCA else Y.iloc[90:])
    small.partial_fit(small_x.iloc[90:], None if cls is AdaptivePCA else small_y.iloc[90:])
    units = np.r_[1e-9, np.ones(X.shape[1] - 1)]
    np.testing.assert_allclose(small.sx_, reference.sx_ * units, rtol=1e-9)
    for history in ("scores_", "hotellings_t2_", "spe_"):
        np.testing.assert_allclose(getattr(small, history), getattr(reference, history), rtol=1e-8, atol=1e-10)
    if cls is AdaptivePLS:
        np.testing.assert_allclose(small.sy_, reference.sy_ * 1e-9, rtol=1e-9)
        np.testing.assert_allclose(small.predictions_ * 1e9, reference.predictions_, rtol=1e-8)


# --------------------------------------------------------------------------- #
# By hand: one update, the rolling SPE limit, the kernel helpers
# --------------------------------------------------------------------------- #


def _signed(vectors: np.ndarray) -> np.ndarray:
    """Flip each column whose largest-magnitude entry is negative (Wold, Esbensen and Geladi, 1987)."""
    largest = vectors[np.abs(vectors).argmax(axis=0), np.arange(vectors.shape[1])]
    return vectors * np.sign(largest)


def _pca_by_svd(X: pd.DataFrame, n_components: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the autoscaled block (sd with ddof=1), signed loadings, score variances and SPE, from numpy's SVD."""
    scaled = ((X - X.mean()) / X.std()).to_numpy()
    _, singular, right = np.linalg.svd(scaled, full_matrices=False)
    loadings = _signed(right[:n_components].T)
    residual = scaled - scaled @ loadings @ loadings.T
    return scaled, loadings, singular[:n_components] ** 2 / (len(X) - 1), np.sqrt((residual**2).sum(axis=1))


def _spe_limit_by_hand(spe: np.ndarray, conf_level: float) -> float:
    """Box's (1954) chi-squared limit g * chi2(h), matched to the mean and variance of the squared SPE."""
    squared = spe**2
    mean, variance = squared.mean(), squared.var(ddof=1)
    return float(np.sqrt(variance / (2 * mean) * stats.chi2.ppf(conf_level, 2 * mean**2 / variance)))


def test_kernel_pca_keeps_the_leading_eigenvectors_signed_and_clips_noise_below_zero() -> None:
    """Eigenvectors in descending order of eigenvalue, each with its largest-magnitude entry positive.

    The kernel is built from known eigenvectors: the leading one, (-0.6, 0.8, 0), is signed by its
    0.8, not by its first entry. An eigenvalue below zero, rounding noise in a kernel X'X, is 0,
    and an eigenvalue below 1 is kept as it is.
    """
    vectors = np.array([[-0.6, 0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]])
    kernel = vectors @ np.diag([3.0, 0.5, -1e-16]) @ vectors.T
    loadings, values = _kernel_pca(kernel, n_components=3)
    np.testing.assert_allclose(loadings, vectors, rtol=0, atol=1e-12)
    np.testing.assert_allclose(values, [3.0, 0.5, 0.0], rtol=1e-12)
    assert values[2] == 0.0


def test_one_update_of_adaptive_pca_by_hand(synthetic_pca_data: pd.DataFrame) -> None:
    """One in-control observation, then one out of control, from the method's equations and numpy.

    The first is monitored with the training model, then moves the center and scale (equations 1a
    and 2a), and the kernel by (1 - mu) X'X + w x x' + f X'X_0 with w = mu (N - 1) and
    f = gamma w ||x||^2 / trace(X'X_0), rescaled to the training trace; x is scaled with the
    moved vectors. The loadings are the kernel's eigenvectors, signed to agree with the ones
    before. The second is not learned from: the model and its drift stay put, and its injection
    and kernel change are 0.
    """
    X = synthetic_pca_data
    mu, gamma, lam, alpha = 0.1, 0.3, 0.2, 0.4
    model = AdaptivePCA(n_components=3, forgetting_factor=mu, gamma=gamma, lambda_center=lam, alpha_scale=alpha)
    model.fit(X)
    scaled, loadings, variances, _ = _pca_by_svd(X, 3)
    centre, scale = X.mean().to_numpy(), X.std().to_numpy()
    kernel = scaled.T @ scaled
    x = X.iloc[5].to_numpy()

    out = model.update(x, label="first")
    scores = (x - centre) / scale @ loadings
    np.testing.assert_allclose(out.scores, scores, rtol=1e-9)
    assert out.hotellings_t2 == pytest.approx(float(np.sum(scores**2 / variances)), rel=1e-9)
    assert out.spe == pytest.approx(float(np.linalg.norm((x - centre) / scale - loadings @ scores)), rel=1e-9)
    assert out.in_control
    assert out.updated

    new_scale = np.sqrt((1 - alpha) * scale**2 + alpha * (x - centre) ** 2)
    new_centre = centre + lam * (x - centre)
    np.testing.assert_allclose(model.sx_, new_scale, rtol=1e-14)
    np.testing.assert_allclose(model.mx_, new_centre, rtol=1e-14)
    x_new = (x - new_centre) / new_scale
    weight = mu * (len(X) - 1)
    injection = gamma * weight * float(x_new @ x_new) / np.trace(kernel)
    moved = (1 - mu) * kernel + weight * np.outer(x_new, x_new) + injection * kernel
    moved *= np.trace(kernel) / np.trace(moved)
    np.testing.assert_allclose(model.XtX_, moved, rtol=1e-12)
    eigenvalues, eigenvectors = np.linalg.eigh(moved)
    new_loadings = eigenvectors[:, ::-1][:, :3]
    new_loadings *= np.sign(np.sum(new_loadings * loadings, axis=0))
    np.testing.assert_allclose(model.loadings_.to_numpy(), new_loadings, rtol=0, atol=1e-10)
    np.testing.assert_allclose(model.explained_variance_, eigenvalues[::-1][:3] / (len(X) - 1), rtol=1e-12)
    np.testing.assert_allclose(model.scaling_factor_for_scores_, np.sqrt(eigenvalues[::-1][:3] / (len(X) - 1)))
    overlap = float(np.sum((loadings.T @ new_loadings) ** 2))

    wild = model.update(x + 50.0)
    assert not wild.in_control
    assert not wild.updated
    np.testing.assert_allclose(model.XtX_, moved, rtol=1e-12)
    assert list(model.distance_.index) == ["first", 1]
    np.testing.assert_allclose(model.distance_, [overlap, overlap], rtol=1e-12)
    np.testing.assert_allclose(model.injection_ratio_, [injection, 0.0], rtol=1e-12)
    change = np.linalg.norm(moved - kernel) / np.linalg.norm(kernel)
    np.testing.assert_allclose(model.kernel_update_norm_, [change, 0.0], rtol=1e-9)
    drift = np.linalg.norm((new_centre - centre) / scale)
    np.testing.assert_allclose(model.center_shift_, [drift, drift], rtol=1e-12)
    spread = np.mean(np.abs(new_scale / scale - 1))
    np.testing.assert_allclose(model.scale_shift_, [spread, spread], rtol=1e-12)


def test_the_rolling_spe_limit_by_hand(synthetic_pca_data: pd.DataFrame) -> None:
    """The SPE limit is Box's, fitted to the last spe_limit_window squared SPEs once there are 20.

    Nineteen training rows leave the window one short of max(20, A + 2): the first update is held
    to the training limit, which comes from the same 19. Its in-control SPE makes 20, and the
    second update's limit is fitted to all 20. With a window of 25 over 30 training rows, only the
    last 25 count.
    """
    train = synthetic_pca_data.iloc[:19]
    _, _, _, spe = _pca_by_svd(train, 2)
    model = AdaptivePCA(n_components=2, conf_level=0.9).fit(train)
    first = model.update(train.iloc[0].to_numpy())
    assert first.in_control
    assert first.spe == pytest.approx(spe[0], rel=1e-9)
    assert first.spe_limit == pytest.approx(_spe_limit_by_hand(spe, 0.9), rel=1e-9)
    second = model.update(train.iloc[1].to_numpy())
    assert second.spe_limit == pytest.approx(_spe_limit_by_hand(np.r_[spe, spe[0]], 0.9), rel=1e-9)

    train = synthetic_pca_data.iloc[:30]
    _, _, _, spe = _pca_by_svd(train, 2)
    model = AdaptivePCA(n_components=2, spe_limit_window=25).fit(train)
    assert model.update(train.iloc[0].to_numpy()).spe_limit == pytest.approx(
        _spe_limit_by_hand(spe[-25:], 0.95), rel=1e-9
    )


# --------------------------------------------------------------------------- #
# Streaming and the guards on it
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("cls", [AdaptivePCA, AdaptivePLS])
def test_partial_fit_is_update_row_by_row(synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame], cls: type) -> None:
    """A labeled frame keeps its labels, an array is numbered from 0; the response rows go with them."""
    X, Y = synthetic_pls_data
    params = {"forgetting_factor": 0.05, "update_when_out_of_control": True}
    by_rows, by_frame, by_array = (_fit_either(cls, X.iloc[:90], Y.iloc[:90], **params) for _ in range(3))
    stream_x = X.iloc[90:100].set_axis([f"r{i}" for i in range(10)])
    stream_y = Y.iloc[90:100] if cls is AdaptivePLS else None
    for pos, label in enumerate(stream_x.index):
        y_row = None if stream_y is None else stream_y.to_numpy()[pos]
        by_rows.update(stream_x.to_numpy()[pos], y_row=y_row, label=label)
    by_frame.partial_fit(stream_x, stream_y)
    by_array.partial_fit(stream_x.to_numpy(), None if stream_y is None else stream_y.to_numpy())
    assert list(by_frame.spe_.index) == list(stream_x.index)
    assert list(by_array.spe_.index) == list(range(10))
    for model in (by_frame, by_array):
        np.testing.assert_array_equal(model.spe_.to_numpy(), by_rows.spe_.to_numpy())
        np.testing.assert_array_equal(model.XtX_, by_rows.XtX_)
        if cls is AdaptivePLS:
            np.testing.assert_array_equal(model.XtY_, by_rows.XtY_)
    if cls is AdaptivePLS:
        assert not np.array_equal(by_rows.XtY_, by_rows.XtY0_)


@pytest.mark.parametrize("cls", [AdaptivePCA, AdaptivePLS])
def test_unlabelled_rows_are_numbered_on_from_the_largest_integer_label(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame], cls: type
) -> None:
    """Each array given to partial_fit, and each update without a label, continues the count (#1082, #1144).

    The count goes on from the largest integer label recorded so far, or from the number of rows
    recorded when that is larger, so the history frames keep one label per row. It went on from the
    number of rows after a label that is not an integer, and so repeated 2 after the labels 2 and "x".
    """
    X, Y = synthetic_pls_data
    model = _fit_either(cls, X.iloc[:90], Y.iloc[:90])
    rows = X.iloc[90:].to_numpy()
    model.partial_fit(rows[:3])
    model.partial_fit(rows[3:5])
    model.partial_fit(X.iloc[95:97].set_axis([20, 21]))
    model.update(rows[7])
    model.partial_fit(X.iloc[98:99].set_axis(["late"]))
    model.partial_fit(rows[9:11])
    model.partial_fit(X.iloc[90:91].set_axis([12]))
    model.update(rows[1])
    assert list(model.spe_.index) == [0, 1, 2, 3, 4, 20, 21, 22, "late", 23, 24, 12, 25]

    mixed = _fit_either(cls, X.iloc[:90], Y.iloc[:90])
    mixed.update(rows[0], label=2)
    mixed.update(rows[1], label="x")
    mixed.update(rows[2])
    assert list(mixed.spe_.index) == [2, "x", 3]


@pytest.mark.parametrize("cls", [AdaptivePCA, AdaptivePLS])
def test_frames_with_pandas_default_row_numbers_are_numbered_on(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame], cls: type
) -> None:
    """A frame whose rows pandas numbered 0, 1, ... carries no labels of its own, so its rows are counted on (#1144).

    Two such frames of ten rows each gave the labels 0 to 9 twice. A frame with labels of its own,
    such as a later slice of a longer frame, keeps them.
    """
    X, Y = synthetic_pls_data
    model = _fit_either(cls, X.iloc[:80], Y.iloc[:80])
    first, second = (X.iloc[start : start + 10].reset_index(drop=True) for start in (80, 90))
    y_rows = None if cls is AdaptivePCA else Y.iloc[80:90].reset_index(drop=True)
    model.partial_fit(first, y_rows)
    model.partial_fit(second, y_rows)
    model.partial_fit(X.iloc[95:97].set_axis(pd.RangeIndex(40, 42)))
    assert list(model.spe_.index) == [*range(20), 40, 41]
    assert model.spe_.index.is_unique


def test_a_history_kept_before_the_count_was_stored_numbers_on_from_it(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """A model pickled before #1144 kept no count; it is read off the labels its history holds."""
    X, _ = synthetic_pls_data
    model = AdaptivePCA(n_components=2).fit(X.iloc[:90])
    model.partial_fit(X.iloc[90:92].set_axis([7, "x"]))
    del model._next_label
    model = pickle.loads(pickle.dumps(model))  # noqa: S301 - a model this test pickled
    model.update(X.iloc[92].to_numpy())
    assert list(model.spe_.index) == [7, "x", 8]
    # One pickled with its count keeps it
    kept = pickle.loads(pickle.dumps(model))  # noqa: S301 - a model this test pickled
    kept.update(X.iloc[93].to_numpy())
    assert list(kept.spe_.index) == [7, "x", 8, 9]
    # One with no history yet numbers its first row 0
    fresh = AdaptivePCA(n_components=2).fit(X.iloc[:90])
    del fresh._next_label
    fresh = pickle.loads(pickle.dumps(fresh))  # noqa: S301 - a model this test pickled
    fresh.update(X.iloc[92].to_numpy())
    assert list(fresh.spe_.index) == [0]
    # One never fitted has neither, and is read back as it was
    unfitted = pickle.loads(pickle.dumps(AdaptivePCA(n_components=2)))  # noqa: S301 - a model this test pickled
    assert unfitted.get_params() == AdaptivePCA(n_components=2).get_params()
    assert not hasattr(unfitted, "_next_label")


@pytest.mark.parametrize("cls", [AdaptivePCA, AdaptivePLS])
def test_no_component_is_refused_by_name(synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame], cls: type) -> None:
    """n_components=0 is refused by the family's count check, which names it (#1071)."""
    X, Y = synthetic_pls_data
    with pytest.raises(ValueError, match=r"^n_components must be >= 1; got 0\.$"):
        cls(n_components=0).fit(X) if cls is AdaptivePCA else cls(n_components=0).fit(X, Y)


def test_adaptive_pca_names_a_count_of_no_component_before_it_reads_the_data() -> None:
    """The setting is checked first, so an X with no column is not what the caller hears about."""
    with pytest.raises(ValueError, match=r"^n_components must be >= 1; got 0\.$"):
        AdaptivePCA(n_components=0).fit(pd.DataFrame(index=range(10)))


def test_adaptive_pls_names_a_count_of_no_component_before_it_reads_the_data() -> None:
    """AdaptivePLS checks the setting first too, so the two classes refuse the same call alike (#1149)."""
    with pytest.raises(ValueError, match=r"^n_components must be >= 1; got 0\.$"):
        AdaptivePLS(n_components=0).fit(pd.DataFrame(index=range(10)), pd.DataFrame({"y": range(10)}))


@pytest.mark.parametrize("cls", [AdaptivePCA, AdaptivePLS])
@pytest.mark.parametrize("window", [10, 19])
def test_a_window_too_short_for_the_rolling_spe_limit_is_refused(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame], cls: type, window: int
) -> None:
    """The rolling SPE limit is refitted only from 20 values, so a shorter window is refused (#1082).

    Such a window can never hold 20 values, and the limit would stay at its training value with no
    sign of it. The refused fit leaves the model unfitted. A window of 20 is accepted, and its limit
    moves as the rows stream in.
    """
    X, Y = synthetic_pls_data
    model = cls(n_components=2, spe_limit_window=window)
    message = rf"^spe_limit_window must be >= 20 \(the larger of 20 and n_components \+ 2, .*\); got {window}\.$"
    with pytest.raises(ValueError, match=message):
        model.fit(X) if cls is AdaptivePCA else model.fit(X, Y)
    with pytest.raises(NotFittedError):
        model.update(X.iloc[0])

    accepted = _fit_either(cls, X.iloc[:150], Y.iloc[:150], spe_limit_window=20)
    limits = {accepted.update(row).spe_limit for row in X.iloc[150:].to_numpy()}
    assert len(limits) > 1


@pytest.mark.parametrize("cls", [AdaptivePCA, AdaptivePLS])
def test_a_model_whose_fit_was_refused_is_not_fitted(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame], cls: type
) -> None:
    """A refused fit sets a few attributes before its check, but leaves the model unfitted for every method."""
    X, Y = synthetic_pls_data
    model = cls(n_components=2, gamma=2.0)
    with pytest.raises(ValueError, match=r"^gamma must lie in \[0, 1\]; got 2\.0\.$"):
        model.fit(X) if cls is AdaptivePCA else model.fit(X, Y)
    assert model.n_components_ == 2
    calls = [lambda: model.partial_fit(X.iloc[:0]), lambda: model.update(X.iloc[0]), lambda: model.transform(X)]
    if cls is AdaptivePLS:
        calls += [lambda: model.predict(X), lambda: model.decompose_prediction(X)]
    for call in calls:
        with pytest.raises(NotFittedError):
            call()


@pytest.mark.parametrize(
    "value", [-0.01, 1.01, np.nan, [0.5, 0.5, -0.1, 0.5, 0.5, 0.5]], ids=["below-0", "above-1", "nan", "one-of-six"]
)
@pytest.mark.parametrize(
    ("cls", "name"),
    [
        (AdaptivePCA, "lambda_center"),
        (AdaptivePCA, "alpha_scale"),
        (AdaptivePLS, "lambda_center"),
        (AdaptivePLS, "alpha_scale"),
        (AdaptivePLS, "lambda_center_y"),
        (AdaptivePLS, "alpha_scale_y"),
    ],
)
def test_an_ewma_factor_outside_0_1_is_refused(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame], cls: type, name: str, value: object
) -> None:
    """Each factor, or each entry of a vector of them, is a fraction; a NaN is refused too (#1029).

    A NaN factor used to pass, and made every center it moved NaN.
    """
    X, Y = synthetic_pls_data
    if name.endswith("_y") and isinstance(value, list):
        value = [-0.1]  # one per response, and there is one
    with pytest.raises(ValueError, match=rf"^{name} must lie in \[0, 1\]; got values outside that range\.$"):
        _fit_either(cls, X, Y, **{name: value})


def test_ewma_factors_of_0_and_1_are_kept_as_one_float_per_variable(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """The bounds are allowed; a scalar is repeated for every variable, as a float."""
    X, Y = synthetic_pls_data
    model = AdaptivePLS(n_components=2, lambda_center=0, alpha_scale=1, lambda_center_y=[1], alpha_scale_y=0)
    model.fit(X, Y)
    for name, expected in [
        ("lambda_center_", np.zeros(6)),
        ("alpha_scale_", np.ones(6)),
        ("lambda_center_y_", np.ones(1)),
        ("alpha_scale_y_", np.zeros(1)),
    ]:
        assert getattr(model, name).dtype == np.float64
        np.testing.assert_array_equal(getattr(model, name), expected)


# --------------------------------------------------------------------------- #
# AdaptivePCA: its settings, its fit, and its projection, by hand
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("cls", [AdaptivePCA, AdaptivePLS])
def test_the_documented_defaults(cls: type) -> None:
    """Each estimator's defaults are the ones its docstring gives."""
    defaults = {
        "forgetting_factor": 0.02,
        "gamma": 0.1,
        "lambda_center": 0.02,
        "alpha_scale": 0.01,
        "update_when_out_of_control": False,
        "adaptive_spe_limit": True,
        "spe_limit_window": 200,
        "conf_level": 0.95,
    }
    if cls is AdaptivePLS:
        defaults |= {"lambda_center_y": 0.02, "alpha_scale_y": 0.01}
    assert cls(n_components=2).get_params() == {"n_components": 2, **defaults}


def _two_pairs() -> pd.DataFrame:
    """Two pairs of tags with no covariance between the pairs, exactly: each row moves one pair, about a mean of 0."""
    return pd.DataFrame(
        {
            "a": [1.0, -1.0, 2.0, -2.0, 0.0, 0.0, 0.0, 0.0],
            "b": [1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
            "c": [0.0, 0.0, 0.0, 0.0, 3.0, -3.0, 1.0, -1.0],
            "d": [0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 3.0, -3.0],
        }
    )


def _scp_by_hand(scaled: np.ndarray, loadings: np.ndarray) -> tuple[np.ndarray, float]:
    """Single-component projection (Nelson, Taylor and MacGregor, 1996) of one row with missing entries.

    Each component in turn: its score is the observed part of the row on the observed part of
    its loading, over that part's squared length (0 when nothing of it is observed), and is
    deflated from the row. The SPE is the length of what is left.
    """
    observed = ~np.isnan(scaled)
    left = scaled[observed]
    scores = []
    for loading in loadings.T:
        part = loading[observed]
        score = left @ part / (part @ part) if part @ part > 1e-8 else 0.0
        left = left - score * part
        scores.append(score)
    return np.array(scores), float(np.linalg.norm(left))


def test_adaptive_pca_projects_a_row_with_missing_values_one_component_at_a_time(
    synthetic_pca_data: pd.DataFrame,
) -> None:
    """The scores and SPE of a row with missing values, by single-component projection, and T2 from those scores.

    On the two pairs, the second component loads only on the missing pair, so its score is 0.
    """
    X = synthetic_pca_data
    model = AdaptivePCA(n_components=3).fit(X)
    _, loadings, variances, _ = _pca_by_svd(X, 3)
    row = X.iloc[3].to_numpy().copy()
    row[[1, 4]] = np.nan
    scores, spe = _scp_by_hand(((row - X.mean()) / X.std()).to_numpy(), loadings)
    out = model.update(row)
    np.testing.assert_allclose(out.scores, scores, rtol=1e-9)
    assert out.spe == pytest.approx(spe, rel=1e-9)
    assert out.hotellings_t2 == pytest.approx(float(np.sum(scores**2 / variances)), rel=1e-9)

    pairs = _two_pairs()
    model = AdaptivePCA(n_components=2).fit(pairs)
    row = np.array([0.5, 1.5, np.nan, np.nan])
    scaled = row / pairs.std().to_numpy()
    first = (scaled[0] + scaled[1]) / np.sqrt(2.0)  # the first loading is (1, 1, 0, 0) / sqrt(2)
    out = model.update(row)
    np.testing.assert_allclose(out.scores, [first, 0.0], rtol=1e-12, atol=1e-15)
    assert out.spe == pytest.approx(abs(scaled[0] - scaled[1]) / np.sqrt(2.0), rel=1e-12)


def test_a_component_with_no_spread_carries_no_t2(synthetic_pca_data: pd.DataFrame) -> None:
    """With a constant tag, the third of three components has no variance, and T2 leaves it out (#1029).

    So do PCA and PLS, through one rule. Its variance used to be raised to eps instead, so a
    row moving the constant tag by 0.01 had a T2 of 4.5e11 and was out of control.
    """
    X = synthetic_pca_data.iloc[:, :3].assign(v2=1.0)
    model = AdaptivePCA(n_components=3).fit(X)
    _, loadings, variances, _ = _pca_by_svd(X.iloc[:, :2], 2)
    row = X.iloc[0].to_numpy() + np.array([0.0, 0.0, 0.01])
    scores = ((row[:2] - X.iloc[:, :2].mean()) / X.iloc[:, :2].std()).to_numpy() @ loadings
    out = model.update(row)
    assert out.hotellings_t2 == pytest.approx(float(np.sum(scores**2 / variances)), rel=1e-9)
    assert out.in_control


def test_adaptive_pca_fits_an_array_with_missing_cells(synthetic_pca_data: pd.DataFrame) -> None:
    """A missing training cell is 0 after centering and scaling (by the observed mean and sd), so adds nothing to X'X.

    An array has its columns and components numbered; the model records its size.
    """
    values = synthetic_pca_data.to_numpy().copy()
    values[[2, 7], [0, 3]] = np.nan
    model = AdaptivePCA(n_components=2).fit(values)
    scaled = np.nan_to_num((values - np.nanmean(values, axis=0)) / np.nanstd(values, axis=0, ddof=1))
    np.testing.assert_allclose(model.XtX0_, scaled.T @ scaled, rtol=1e-12)
    assert (model.n_features_in_, model.n_samples_, model.n_components_) == (8, 250, 2)
    assert list(model.loadings_.index) == list(range(8))
    assert list(model.loadings_.columns) == [1, 2]
    factor = model.scaling_factor_for_scores_
    assert (list(factor.index), factor.name) == ([1, 2], "Standard deviation per score")
    np.testing.assert_allclose(factor, np.sqrt(model.explained_variance_), rtol=1e-15)


@pytest.mark.parametrize("cls", [AdaptivePCA, AdaptivePLS])
def test_the_bounds_of_the_forgetting_factor_and_gamma_are_allowed(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame], cls: type
) -> None:
    """Both are checked to lie in [0, 1], inclusive."""
    X, Y = synthetic_pls_data
    for value in (0.0, 1.0):
        model = _fit_either(cls, X, Y, forgetting_factor=value, gamma=value)
        assert (model.forgetting_factor, model.gamma) == (value, value)


def test_the_t2_limit_and_each_field_of_an_update(synthetic_pca_data: pd.DataFrame) -> None:
    """The T2 limit is the F-based one for a new row, A (N - 1)(N + 1) / (N (N - A)) F(A, N - A), at conf_level."""
    X = synthetic_pca_data
    model = AdaptivePCA(n_components=3, conf_level=0.9).fit(X)
    n = len(X)
    limit = 3 * (n - 1) * (n + 1) / (n * (n - 3)) * stats.f.ppf(0.9, 3, n - 3)
    out = model.update(X.iloc[0].to_numpy())
    assert out.hotellings_t2_limit == pytest.approx(limit, rel=1e-12)
    assert out.distance == model.distance_.iloc[-1]
    assert out.updated is True
    assert out.in_control is True
    wild = model.update(X.iloc[0].to_numpy() + 50.0)
    assert (wild.updated, wild.in_control) == (False, False)
    assert sorted(out) == sorted(
        ["scores", "hotellings_t2", "spe", "spe_limit", "hotellings_t2_limit", "in_control", "updated", "distance"]
    )


def test_with_19_components_the_rolling_spe_limit_needs_a_window_of_21() -> None:
    """With 19 components the rolling limit is fitted to at least A + 2 = 21 SPEs, so a window of 20 is refused."""
    rng = np.random.default_rng(3)
    train = pd.DataFrame(rng.standard_normal((30, 25)))
    _, _, _, spe = _pca_by_svd(train, 19)
    model = AdaptivePCA(n_components=19, spe_limit_window=21).fit(train)
    assert model.update(train.iloc[0].to_numpy()).spe_limit == pytest.approx(
        _spe_limit_by_hand(spe[-21:], 0.95), rel=1e-9
    )
    with pytest.raises(ValueError, match=r"^spe_limit_window must be >= 21 \(.*\); got 20\.$"):
        AdaptivePCA(n_components=19, spe_limit_window=20).fit(train)


def test_the_default_window_holds_the_last_200_training_spes(synthetic_pca_data: pd.DataFrame) -> None:
    """Of the 250 training rows, the first update's limit is fitted to the last 200 SPEs."""
    _, _, _, spe = _pca_by_svd(synthetic_pca_data, 3)
    model = AdaptivePCA(n_components=3).fit(synthetic_pca_data)
    limit = model.update(synthetic_pca_data.iloc[0].to_numpy()).spe_limit
    assert limit == pytest.approx(_spe_limit_by_hand(spe[-200:], 0.95), rel=1e-9)


def test_a_model_of_constant_tags_is_refused() -> None:
    """Every tag constant tells no row apart: refused, as across the family (#1144).

    The model was fitted with a kernel X'X of zeros, which every update left at zeros.
    """
    X = pd.DataFrame({"a": [2.0] * 5, "b": [-1.0] * 5})
    with pytest.raises(NotEnoughVarianceError, match=r"^There is no variance in X: every column is constant"):
        AdaptivePCA(n_components=2, update_when_out_of_control=True).fit(X)


def test_one_update_of_a_kernel_of_trace_1() -> None:
    """Two rows and one varying tag: X'X is [[1, 0], [0, 0]], whose trace and norm are 1.

    With gamma = mu = 1 and no moving center or scale, the new kernel is x x' + f [[1, 0], [0, 0]]
    with f = ||x||^2, rescaled to a trace of 1; the kernel change is its distance from the old one.
    """
    X = pd.DataFrame({"a": [0.0, 1.0], "b": [3.0, 3.0]})
    params = {"forgetting_factor": 1.0, "gamma": 1.0, "lambda_center": 0.0, "alpha_scale": 0.0}
    model = AdaptivePCA(n_components=2, update_when_out_of_control=True, **params).fit(X)
    x = np.array([(0.25 - 0.5) / np.sqrt(0.5), 0.5])  # scaled by the training mean and sd; a constant tag by 1
    kernel = np.diag([1.0, 0.0])
    moved = np.outer(x, x) + float(x @ x) * kernel
    moved /= np.trace(moved)
    model.update(np.array([0.25, 3.5]))
    np.testing.assert_allclose(model.XtX_, moved, rtol=1e-12)
    np.testing.assert_allclose(model.injection_ratio_, [float(x @ x)], rtol=1e-12)
    np.testing.assert_allclose(model.kernel_update_norm_, [np.linalg.norm(moved - kernel)], rtol=1e-12)
    np.testing.assert_allclose(model.explained_variance_[0], np.linalg.eigvalsh(moved)[-1], rtol=1e-12)


def test_an_update_with_a_missing_value_puts_it_at_the_centre_in_the_kernel(synthetic_pca_data: pd.DataFrame) -> None:
    """The kernel takes the row scaled with the moved center and scale, its missing entry as 0; None is missing too."""
    X = synthetic_pca_data
    mu, gamma = 0.2, 0.0
    model = AdaptivePCA(n_components=3, forgetting_factor=mu, gamma=gamma, update_when_out_of_control=True).fit(X)
    kernel = model.XtX0_.copy()
    row = X.iloc[4].to_numpy().copy()
    row[2] = np.nan
    centre, scale = model.mx_.copy(), model.sx_.copy()
    model.update([*row[:2], None, *row[3:]])
    new_scale = np.sqrt(0.99 * scale**2 + 0.01 * (row - centre) ** 2)
    new_centre = centre + 0.02 * (row - centre)
    x = np.nan_to_num((row - new_centre) / new_scale)
    assert x[2] == 0.0
    moved = (1 - mu) * kernel + mu * (len(X) - 1) * np.outer(x, x)
    np.testing.assert_allclose(model.XtX_, moved * np.trace(kernel) / np.trace(moved), rtol=1e-12)


def test_adaptive_pca_transform_by_hand(synthetic_pca_data: pd.DataFrame) -> None:
    """Scores of the current model, with no update: of an array, a labeled frame, mixed types, no rows."""
    X = synthetic_pca_data
    model = AdaptivePCA(n_components=2).fit(X)
    _, loadings, _, _ = _pca_by_svd(X, 2)
    np.testing.assert_allclose(model.loadings_, loadings, rtol=0, atol=1e-12)
    assert list(model.loadings_.index) == list(X.columns)
    rows = X.iloc[:4]
    expected = ((rows - X.mean()) / X.std()).to_numpy() @ loadings
    labelled = rows.set_axis(["p", "q", "r", "s"])
    np.testing.assert_allclose(model.transform(labelled), expected, rtol=1e-9)
    assert list(model.transform(labelled).index) == ["p", "q", "r", "s"]
    assert list(model.transform(labelled).columns) == [1, 2]
    by_array = model.transform(rows.to_numpy())
    assert list(by_array.index) == [0, 1, 2, 3]
    np.testing.assert_allclose(by_array, expected, rtol=1e-9)
    mixed = rows.astype({"v0": "Float64"}).assign(v1=[True, False, True, False])
    mixed.loc[mixed.index[1], "v0"] = pd.NA
    flags = rows.assign(v1=[1.0, 0.0, 1.0, 0.0]).astype(float)
    flags.iloc[1, 0] = np.nan
    np.testing.assert_allclose(model.transform(mixed), model.transform(flags), rtol=1e-15)
    assert model.transform(rows.iloc[:0]).shape == (0, 2)
    assert model.distance_.empty


@pytest.mark.parametrize("cls", [AdaptivePCA, AdaptivePLS])
def test_partial_fit_reads_a_frame_of_mixed_types(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame], cls: type
) -> None:
    """A nullable column's missing value is NaN, and a flag is 0 or 1, in X and in Y alike."""
    X, Y = synthetic_pls_data
    mixed_model, float_model = (_fit_either(cls, X, Y, update_when_out_of_control=True) for _ in range(2))
    rows = X.iloc[:3].astype({"x0": "Float64"}).assign(x1=[True, False, True])
    rows.loc[rows.index[1], "x0"] = pd.NA
    floats = rows.astype({"x0": float, "x1": float})
    y_mixed = Y.iloc[:3].astype("Float64")
    y_mixed.iloc[2, 0] = pd.NA
    mixed_model.partial_fit(rows, y_mixed if cls is AdaptivePLS else None)
    float_model.partial_fit(floats, y_mixed.astype(float) if cls is AdaptivePLS else None)
    np.testing.assert_array_equal(mixed_model.XtX_, float_model.XtX_)
    np.testing.assert_array_equal(mixed_model.spe_, float_model.spe_)


# --------------------------------------------------------------------------- #
# AdaptivePLS by hand
# --------------------------------------------------------------------------- #


def _autoscale(X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the block centered and scaled by its mean and sd (ddof=1), a missing cell as 0, and the two vectors."""
    centre, scale = X.mean().to_numpy(), X.std().to_numpy()
    return np.nan_to_num((X.to_numpy() - centre) / scale), centre, scale


_PLS_RATES = {"mu": 0.2, "gamma": 0.3, "lam": 0.1, "alpha": 0.2, "lam_y": 0.3, "alpha_y": 0.4}


def _ldpe_after_one_update(ldpe_data: tuple[pd.DataFrame, pd.DataFrame]) -> tuple[AdaptivePLS, Bunch, dict]:
    """Fit AdaptivePLS to 40 LDPE rows, update it with the 41st and its five responses; return the steps by hand.

    The training kernels and kernel model from the autoscaled block, and the center and scale of X and
    Y after the update by the EWMA equations.
    """
    X, Y = ldpe_data
    r = _PLS_RATES
    model = AdaptivePLS(
        n_components=3,
        forgetting_factor=r["mu"],
        gamma=r["gamma"],
        lambda_center=r["lam"],
        alpha_scale=r["alpha"],
        lambda_center_y=r["lam_y"],
        alpha_scale_y=r["alpha_y"],
        update_when_out_of_control=True,
    ).fit(X.iloc[:40], Y.iloc[:40])
    xs, centre, scale = _autoscale(X.iloc[:40])
    ys, y_centre, y_scale = _autoscale(Y.iloc[:40])
    x, y = X.iloc[40].to_numpy(), Y.iloc[40].to_numpy()
    out = model.update(x, y_row=y, label="lab")
    hand = {
        "x": x,
        "y": y,
        "kernel_xx": xs.T @ xs,
        "kernel_xy": xs.T @ ys,
        "centre": centre,
        "scale": scale,
        "y_centre": y_centre,
        "y_scale": y_scale,
        "new_centre": centre + r["lam"] * (x - centre),
        "new_scale": np.sqrt((1 - r["alpha"]) * scale**2 + r["alpha"] * (x - centre) ** 2),
        "new_y_centre": y_centre + r["lam_y"] * (y - y_centre),
        "new_y_scale": np.sqrt((1 - r["alpha_y"]) * y_scale**2 + r["alpha_y"] * (y - y_centre) ** 2),
    }
    hand["training"] = _kernel_pls(hand["kernel_xx"], hand["kernel_xy"], 3)
    return model, out, hand


def test_one_update_of_adaptive_pls_by_hand(ldpe_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """One observation with its five responses, from the method's equations; the model from the moved kernels.

    X'Y moves as X'X does: (1 - mu) X'Y + w x y' + f X'Y_0, with X'X's own w = mu (N - 1) and
    f = gamma w ||x||^2 / trace(X'X_0), and rescaled by the factor that returns X'X to its training trace.
    The weights, loadings and coefficients are the Dayal-MacGregor kernel model of the moved kernels,
    signed to agree with the loadings before.
    """
    X, Y = ldpe_data
    model, out, h = _ldpe_after_one_update(ldpe_data)
    mu, gamma = _PLS_RATES["mu"], _PLS_RATES["gamma"]
    weights0, loadings0, direct0, y_loadings0, _ = h["training"]
    np.testing.assert_allclose(model.XtY0_, h["kernel_xy"], rtol=1e-12)
    scores = (h["x"] - h["centre"]) / h["scale"] @ direct0
    np.testing.assert_allclose(out.scores, scores, rtol=1e-9)
    np.testing.assert_allclose(out.prediction, scores @ y_loadings0.T * h["y_scale"] + h["y_centre"], rtol=1e-9)
    np.testing.assert_allclose(model.prediction_channels_.loc["lab"].xs("static", level="channel"), out.prediction)

    np.testing.assert_allclose(model.my_, h["new_y_centre"], rtol=1e-14)
    np.testing.assert_allclose(model.sy_, h["new_y_scale"], rtol=1e-14)
    x_new = (h["x"] - h["new_centre"]) / h["new_scale"]
    y_new = (h["y"] - h["new_y_centre"]) / h["new_y_scale"]
    weight = mu * 39  # N - 1
    injection = gamma * weight * float(x_new @ x_new) / np.trace(h["kernel_xx"])
    moved_xx, moved_xy = (
        (1 - mu) * kernel + weight * np.outer(x_new, new) + injection * kernel
        for kernel, new in ((h["kernel_xx"], x_new), (h["kernel_xy"], y_new))
    )
    moved_xy *= np.trace(h["kernel_xx"]) / np.trace(moved_xx)
    np.testing.assert_allclose(model.XtY_, moved_xy, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(model.injection_ratio_, [injection], rtol=1e-12)

    weights, loadings, direct, y_loadings, ssq = _kernel_pls(model.XtX_, moved_xy, 3)
    signs = np.sign(np.sum(loadings * loadings0, axis=0))
    np.testing.assert_allclose(model.x_weights_, weights * signs, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(model.x_loadings_, loadings * signs, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(model.direct_weights_, direct * signs, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(model.explained_variance_, ssq / 39, rtol=1e-10)
    beta, beta0 = direct @ y_loadings.T, direct0 @ y_loadings0.T
    raw = beta * h["new_y_scale"][np.newaxis, :] / h["new_scale"][:, np.newaxis]
    np.testing.assert_allclose(model.beta_coefficients_, raw, rtol=1e-8, atol=1e-12)
    assert list(model.beta_coefficients_.index) == list(X.columns)
    assert list(model.beta_coefficients_.columns) == list(Y.columns)
    shift = np.linalg.norm(beta - beta0) / np.linalg.norm(beta0)
    np.testing.assert_allclose(model.beta_shift_, [shift], rtol=1e-8)
    overlap = float(np.sum((weights0.T @ (weights * signs)) ** 2))
    assert out.distance == model.distance_.iloc[-1] == pytest.approx(overlap, rel=1e-10)


def test_the_prediction_channels_of_the_next_row_by_hand(ldpe_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """After one update, the next row's prediction splits into the training model's, then two corrections.

    The preprocessing channel moves the center and scale with the training coefficients; the kernel
    channel then moves the coefficients, those of the kernel model of the moved kernels.
    """
    X, _ = ldpe_data
    model, _, h = _ldpe_after_one_update(ldpe_data)
    _, _, direct0, y_loadings0, _ = h["training"]
    beta0 = direct0 @ y_loadings0.T
    _, _, direct, y_loadings, _ = _kernel_pls(model.XtX_, model.XtY_, 3)
    beta = direct @ y_loadings.T  # the signs of R and C cancel
    following = X.iloc[41].to_numpy()
    static = h["y_centre"] + h["y_scale"] * (beta0.T @ ((following - h["centre"]) / h["scale"]))
    moved = (following - h["new_centre"]) / h["new_scale"]
    preprocessing = h["new_y_centre"] + h["new_y_scale"] * (beta0.T @ moved) - static
    kernel = h["new_y_scale"] * ((beta - beta0).T @ moved)
    second = model.update(following)
    channels = model.prediction_channels_.loc[1]
    for channel, expected in [("static", static), ("preprocessing", preprocessing), ("kernel", kernel)]:
        np.testing.assert_allclose(channels.xs(channel, level="channel"), expected, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(second.prediction, static + preprocessing + kernel, rtol=1e-8)


def test_adaptive_pls_fits_arrays_with_missing_cells(synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """Missing training cells are 0 in both kernels, after centering and scaling; arrays have numbered names."""
    X, Y = synthetic_pls_data
    x, y = X.to_numpy().copy(), Y.to_numpy().copy()
    x[[3, 9], [1, 4]] = np.nan
    y[5, 0] = np.nan
    model = AdaptivePLS(n_components=2).fit(x, y)
    xs, _, _ = _autoscale(pd.DataFrame(x))
    ys, _, _ = _autoscale(pd.DataFrame(y))
    np.testing.assert_allclose(model.XtX0_, xs.T @ xs, rtol=1e-12)
    np.testing.assert_allclose(model.XtY0_, xs.T @ ys, rtol=1e-12)
    assert (model.n_features_in_, model.n_targets_, model.n_samples_) == (6, 1, 180)
    assert list(model.x_loadings_.index) == list(range(6))
    assert list(model.predict(x[:2]).columns) == [0]


def test_adaptive_pls_refuses_a_component_the_data_cannot_give() -> None:
    """Six columns built from two latent variables give two components: a third is refused by name, as PLS does.

    The training fit is asked for the model's own number of components. Asked for as many as the data give
    instead, it would end at two without a word, and the adaptive model would go on with a third that is
    rounding error.
    """
    rng = np.random.default_rng(3)
    latent = rng.standard_normal((60, 2))
    X = pd.DataFrame(latent @ rng.standard_normal((2, 6)))
    Y = pd.DataFrame(latent @ rng.standard_normal((2, 1)) + 0.1 * rng.standard_normal((60, 1)))
    assert np.linalg.matrix_rank(X.to_numpy()) == 2
    assert AdaptivePLS(n_components=2).fit(X, Y).n_components_ == 2
    with pytest.raises(NotEnoughVarianceError, match=r"no variance left in the data array for X: .* component 2\.$"):
        AdaptivePLS(n_components=3).fit(X, Y)


def test_the_training_spe_limit_of_adaptive_pls_by_hand(synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """The SPE of each training row after A components, its limit at conf_level, from the kernel model by hand."""
    X, Y = synthetic_pls_data
    xs, _, _ = _autoscale(X)
    ys, _, _ = _autoscale(Y)
    _, loadings, direct, _, _ = _kernel_pls(xs.T @ xs, xs.T @ ys, 2)
    spe = np.linalg.norm(xs - xs @ direct @ loadings.T, axis=1)
    model = AdaptivePLS(n_components=2, adaptive_spe_limit=False, conf_level=0.9).fit(X, Y)
    out = model.update(X.iloc[0].to_numpy())
    assert out.spe == pytest.approx(spe[0], rel=1e-9)
    assert out.spe_limit == pytest.approx(_spe_limit_by_hand(spe, 0.9), rel=1e-6)
    n = len(X)
    assert out.hotellings_t2_limit == pytest.approx(2 * (n - 1) * (n + 1) / (n * (n - 2)) * stats.f.ppf(0.9, 2, n - 2))
    assert (out.in_control, out.updated) == (True, True)
    assert sorted(out) == sorted(
        [
            "scores",
            "prediction",
            "hotellings_t2",
            "spe",
            "spe_limit",
            "hotellings_t2_limit",
            "in_control",
            "updated",
            "distance",
        ]
    )


def test_adaptive_pls_projects_a_row_with_missing_values_along_its_weights(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Each score is read along the observed part of a weight, and the row deflated along the observed loading.

    On the two pairs with one response on each pair, each weight lies on one pair, so the second
    component's score is 0 when its pair is missing.
    """
    X, Y = synthetic_pls_data
    model = AdaptivePLS(n_components=2).fit(X, Y)
    xs, centre, scale = _autoscale(X)
    ys, y_centre, y_scale = _autoscale(Y)
    weights, loadings, _, y_loadings, ssq = _kernel_pls(xs.T @ xs, xs.T @ ys, 2)
    row = X.iloc[2].to_numpy().copy()
    row[[0, 3]] = np.nan
    observed = ~np.isnan(row)
    left = ((row - centre) / scale)[observed]
    scores = np.zeros(2)
    for a in range(2):
        along = weights[observed, a]
        scores[a] = left @ along / (along @ along)
        left = left - scores[a] * loadings[observed, a]
    out = model.update(row)
    np.testing.assert_allclose(out.scores, scores, rtol=1e-9)
    assert out.spe == pytest.approx(float(np.linalg.norm(left)), rel=1e-9)
    assert out.hotellings_t2 == pytest.approx(float(np.sum(scores**2 / (ssq / 179))), rel=1e-9)
    np.testing.assert_allclose(out.prediction, scores @ y_loadings.T * y_scale + y_centre, rtol=1e-9)

    pairs = _two_pairs()
    responses = pd.DataFrame({"ab": pairs["a"] + pairs["b"], "cd": 0.5 * (pairs["c"] + pairs["d"])})
    model = AdaptivePLS(n_components=2).fit(pairs, responses)
    weights = model.x_weights_.to_numpy()
    np.testing.assert_allclose([weights[2:, 0], weights[:2, 1]], np.zeros((2, 2)), rtol=0, atol=1e-15)
    out = model.update(np.array([0.5, 1.5, np.nan, np.nan]))
    assert out.scores[1] == 0.0


def test_a_sign_flip_of_the_kernel_model_is_undone(synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """With mu = 1 and two responses, the model after one row is that row's direction, signed by the eigensolver.

    Two models, one fed a row and the other its mirror about the center, get opposite raw signs from
    the same eigenvector of the same Y'X X'Y, so one of the two is flipped. Both keep loadings that
    point the way the training ones did, and their weights and direct weights go with them.
    """
    X, Y = synthetic_pls_data
    Y2 = Y.assign(z=X["x0"] - X["x1"])
    params = {"forgetting_factor": 1.0, "gamma": 0.0, "lambda_center": 0.0, "alpha_scale": 0.0}
    params |= {"lambda_center_y": 0.0, "alpha_scale_y": 0.0, "update_when_out_of_control": True}
    for row in (X.iloc[7].to_numpy(), 2 * X.mean().to_numpy() - X.iloc[7].to_numpy()):
        model = AdaptivePLS(n_components=1, **params).fit(X, Y2)
        before = model.x_loadings_.to_numpy()
        model.update(row, y_row=Y2.iloc[7].to_numpy())
        loadings = model.x_loadings_.to_numpy()
        assert float(loadings[:, 0] @ before[:, 0]) > 0
        x = (row - model.mx_) / model.sx_
        direction = np.sign(loadings[:, 0] @ x)
        np.testing.assert_allclose(model.x_weights_.to_numpy()[:, 0], direction * x / np.linalg.norm(x), rtol=1e-9)
        np.testing.assert_allclose(model.direct_weights_.to_numpy()[:, 0], direction * x / np.linalg.norm(x), rtol=1e-9)


def test_adaptive_pls_reads_rows_of_any_kind(synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """predict, transform and decompose_prediction of an array, a labeled frame, a frame of mixed types, no rows."""
    X, Y = synthetic_pls_data
    model = AdaptivePLS(n_components=2, forgetting_factor=0.1, update_when_out_of_control=True).fit(X, Y)
    model.partial_fit(X.iloc[:20], Y.iloc[:20])
    rows = X.iloc[30:33].set_axis(["p", "q", "r"])
    mixed = rows.astype({"x0": "Float64"}).assign(x1=[True, False, True])
    mixed.loc["q", "x0"] = pd.NA
    floats = rows.assign(x1=[1.0, 0.0, 1.0])
    floats.loc["q", "x0"] = np.nan
    for method in ("predict", "transform", "decompose_prediction"):
        by_frame = getattr(model, method)(floats)
        assert list(by_frame.index) == ["p", "q", "r"]
        pd.testing.assert_frame_equal(getattr(model, method)(mixed), by_frame)
        by_array = getattr(model, method)(floats.to_numpy())
        assert list(by_array.index) == [0, 1, 2]
        np.testing.assert_array_equal(by_array.to_numpy(), by_frame.to_numpy())
        assert getattr(model, method)(rows.iloc[:0]).shape == (0, by_frame.shape[1])
    np.testing.assert_allclose(model.decompose_prediction(floats)["adaptive"], model.predict(floats)["y"], rtol=1e-12)
    assert list(model.transform(floats).columns) == [1, 2]
    assert list(model.predict(floats).columns) == ["y"]


def test_the_channels_of_no_rows_and_of_several_responses_keep_their_labels(
    ldpe_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """With no history the channels are an empty frame; with five responses each keeps its label."""
    X, Y = ldpe_data
    model = AdaptivePLS(n_components=2).fit(X, Y)
    assert model.prediction_channels_.shape == (0, 20)
    assert model.predict(X.iloc[:0]).shape == (0, 5)
    channels = model.decompose_prediction(X.iloc[[3, 5]])
    assert list(channels.index) == list(X.index[[3, 5]])
    assert list(channels.columns[:4]) == [(Y.columns[0], c) for c in ("static", "preprocessing", "kernel", "adaptive")]


# --------------------------------------------------------------------------- #
# The adaptation plot
# --------------------------------------------------------------------------- #


def _traces(fig: object) -> list[tuple[object, ...]]:
    """Return each trace's name, line color, width and dash, and the axes it is drawn on."""
    return [(t.name, t.line.color, t.line.width, t.line.dash, t.xaxis, t.yaxis) for t in fig.data]


def _axes(fig: object) -> list[str]:
    """Return the names of the figure's axes."""
    return sorted(key for key in fig.layout.to_plotly_json() if "axis" in key)


def test_the_adaptation_plot_of_adaptive_pls(synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """Three panels sharing their x axis: the channels with their total on a right axis, then the two drifts.

    Each trace is drawn from the history it names, over the history's labels. The channel axis spans
    1.05 times the largest channel, the total's twice that; the panels split the height of 3 x 270
    with 0.07 between them.
    """
    X, Y = synthetic_pls_data
    model = AdaptivePLS(n_components=3, forgetting_factor=0.05, update_when_out_of_control=True)
    model.fit(X.iloc[:90], Y.iloc[:90]).partial_fit(X.iloc[90:], Y.iloc[90:])
    fig = model.adaptation_plot()
    channels = model.prediction_channels_
    assert _traces(fig) == [
        ("Centering + scaling", "#1f4e79", 1, None, "x", "y"),
        ("Kernel (subspace/regression)", "#c55a11", 1, None, "x", "y"),
        ("Total (right axis)", "#222222", 1, None, "x", "y2"),
        ("Center migration [training SD]", "#1f4e79", 1, None, "x2", "y3"),
        ("Scale change [fraction]", "#2e75b6", 1, "dash", "x2", "y3"),
        ("Subspace rotation (A - distance)", "#c55a11", 1, None, "x3", "y4"),
        ("Regression change", "#e0912f", 1, "dash", "x3", "y4"),
    ]
    histories = [
        channels["preprocessing"],
        channels["kernel"],
        channels["preprocessing"] + channels["kernel"],
        model.center_shift_,
        model.scale_shift_,
        3 - model.distance_,
        model.beta_shift_,
    ]
    for trace, history in zip(fig.data, histories, strict=True):
        assert list(trace.x) == list(range(90, 180))
        np.testing.assert_allclose(np.asarray(trace.y, dtype=float), history.to_numpy(), rtol=1e-15)

    layout = fig.layout
    titles = ["Prediction departure from static, by channel", "Preprocessing drift", "Kernel drift"]
    assert [note.text for note in layout.annotations] == titles
    assert _axes(fig) == ["xaxis", "xaxis2", "xaxis3", "yaxis", "yaxis2", "yaxis3", "yaxis4"]
    assert (layout.xaxis.matches, layout.xaxis2.matches) == ("x3", "x3")
    span = float(channels[["preprocessing", "kernel"]].abs().to_numpy().max())
    assert (layout.yaxis.title.text, layout.yaxis2.title.text) == ("Channel", "Total")
    np.testing.assert_allclose(layout.yaxis.range, [-1.05 * span, 1.05 * span], rtol=1e-15)
    np.testing.assert_allclose(layout.yaxis2.range, [-2.1 * span, 2.1 * span], rtol=1e-15)
    panel = (1 - 2 * 0.07) / 3
    domains = [layout.yaxis.domain, layout.yaxis3.domain, layout.yaxis4.domain]
    np.testing.assert_allclose(domains, [[1 - panel, 1], [panel + 0.07, 2 * panel + 0.07], [0, panel]], atol=1e-12)
    assert layout.height == 810
    assert (layout.margin.l, layout.margin.r, layout.margin.t, layout.margin.b) == (70, 70, 40, 40)
    assert layout.legend.font.size == 9


def test_the_adaptation_plot_of_adaptive_pca(synthetic_pca_data: pd.DataFrame) -> None:
    """Two panels, the drifts only, on a height of 2 x 270 with 0.09 between them."""
    model = AdaptivePCA(n_components=2, forgetting_factor=0.05, update_when_out_of_control=True)
    model.fit(synthetic_pca_data).partial_fit(synthetic_pca_data.iloc[:30].set_axis([f"r{i}" for i in range(30)]))
    fig = model.adaptation_plot()
    assert _traces(fig) == [
        ("Center migration [training SD]", "#1f4e79", 1, None, "x", "y"),
        ("Scale change [fraction]", "#2e75b6", 1, "dash", "x", "y"),
        ("Subspace rotation (A - distance)", "#c55a11", 1, None, "x2", "y2"),
    ]
    for trace, history in zip(fig.data, [model.center_shift_, model.scale_shift_, 2 - model.distance_], strict=True):
        assert list(trace.x) == [f"r{i}" for i in range(30)]
        np.testing.assert_allclose(np.asarray(trace.y, dtype=float), history.to_numpy(), rtol=1e-15)
    layout = fig.layout
    assert [note.text for note in layout.annotations] == ["Preprocessing drift", "Kernel drift"]
    assert _axes(fig) == ["xaxis", "xaxis2", "yaxis", "yaxis2"]
    assert layout.xaxis.matches == "x2"
    panel = (1 - 0.09) / 2
    np.testing.assert_allclose([layout.yaxis.domain, layout.yaxis2.domain], [[1 - panel, 1], [0, panel]], atol=1e-12)
    assert layout.height == 540
    assert (layout.margin.l, layout.margin.r, layout.margin.t, layout.margin.b) == (70, 70, 40, 40)
    assert layout.legend.font.size == 9


def test_adaptive_pls_shows_no_channels_before_a_history_or_for_several_responses(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame], ldpe_data: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    """The channel panel needs a history of one response: without one, the plot is the drifts' two panels."""
    X, Y = synthetic_pls_data
    fresh = AdaptivePLS(n_components=2).fit(X, Y).adaptation_plot()
    assert (len(fresh.data), fresh.layout.height) == (3, 540)
    X5, Y5 = ldpe_data
    model = AdaptivePLS(n_components=2, update_when_out_of_control=True).fit(X5.iloc[:40], Y5.iloc[:40])
    several = model.partial_fit(X5.iloc[40:], Y5.iloc[40:]).adaptation_plot()
    assert [trace.name for trace in several.data] == [
        "Center migration [training SD]",
        "Scale change [fraction]",
        "Subspace rotation (A - distance)",
    ]


def test_the_channel_axes_of_a_frozen_model_span_1(synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """Nothing moves, so every channel is 0, and the channel axes span 1.05 and 2.1 rather than 0."""
    X, Y = synthetic_pls_data
    frozen = {"forgetting_factor": 0.0, "gamma": 0.0, "lambda_center": 0.0, "alpha_scale": 0.0}
    frozen |= {"lambda_center_y": 0.0, "alpha_scale_y": 0.0, "update_when_out_of_control": True}
    model = AdaptivePLS(n_components=2, **frozen).fit(X.iloc[:90], Y.iloc[:90])
    model.partial_fit(X.iloc[90:95], Y.iloc[90:95])
    np.testing.assert_array_equal(model.prediction_channels_[["preprocessing", "kernel"]], np.zeros((5, 2)))
    layout = model.adaptation_plot().layout
    assert (tuple(layout.yaxis.range), tuple(layout.yaxis2.range)) == ((-1.05, 1.05), (-2.1, 2.1))


def test_the_channel_axes_span_the_rows_shown(synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """With rows left out by ``valid``, the axes span the largest channel of the rows kept."""
    X, Y = synthetic_pls_data
    model = AdaptivePLS(n_components=3, forgetting_factor=0.05, update_when_out_of_control=True)
    model.fit(X.iloc[:90], Y.iloc[:90]).partial_fit(X.iloc[90:], Y.iloc[90:])
    valid = np.arange(90) % 3 == 0
    span = float(model.prediction_channels_[["preprocessing", "kernel"]].abs().to_numpy()[valid].max())
    layout = model.adaptation_plot(valid=valid).layout
    np.testing.assert_allclose(layout.yaxis.range, [-1.05 * span, 1.05 * span], rtol=1e-15)


@pytest.mark.parametrize("estimator", [AdaptivePCA, AdaptivePLS])
def test_a_column_with_no_observed_value_is_named_and_left_out(
    estimator: type, synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    """Named in the family's warning, and a value a new row has in it adds nothing, as in PCA and PLS (#1098, #1149).

    AdaptivePCA left the column out without a word. Both models put the scaled value of a new row
    in that column into its SPE, and an update moved the column's center toward it.
    """
    X, y = synthetic_pls_data
    X = X.assign(**{X.columns[2]: np.nan})
    args = (X,) if estimator is AdaptivePCA else (X, y)
    with pytest.warns(UserWarning, match=rf"^Block X has columns with no observed values, .*: '{X.columns[2]}'\."):
        model = estimator(n_components=2).fit(*args)
    rows = X.iloc[:5].to_numpy()
    filled = rows.copy()
    filled[:, 2] = 1e3
    np.testing.assert_array_equal(model.transform(filled).to_numpy(), model.transform(rows).to_numpy())
    centre = model.mx_.copy()
    with_value, without = clone(model).fit(*args), model
    for row, other in zip(filled, rows, strict=True):
        got, expected = with_value.update(row), without.update(other)
        assert (got.spe, got.hotellings_t2) == (expected.spe, expected.hotellings_t2)
    assert with_value.mx_[2] == centre[2]
    # Read at 0 once scaled, the column adds nothing to a row's SPE: the model fitted without it gives the same
    dropped = X.drop(columns=X.columns[2])
    reference = estimator(n_components=2).fit(*((dropped,) if estimator is AdaptivePCA else (dropped, y)))
    for row in rows:
        reference.update(np.delete(row, 2))
    np.testing.assert_allclose(without.spe_, reference.spe_, rtol=1e-9)


@pytest.mark.parametrize("estimator", [AdaptivePCA, AdaptivePLS])
def test_a_model_pickled_before_columns_were_left_out_reads_every_column(
    estimator: type, synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    """A model pickled before #1098 kept no record of a column left out, and left none out."""
    X, y = synthetic_pls_data
    model = estimator(n_components=2).fit(*((X,) if estimator is AdaptivePCA else (X, y)))
    rows = X.iloc[:5].to_numpy()
    expected = model.transform(rows)
    del model._unobserved_columns
    pd.testing.assert_frame_equal(model.transform(rows), expected)


def _new_row_t2_limit(level: float, a: int, n: int) -> float:
    """Tracy, Young and Mason (1992): ``A (N^2 - 1) / (N (N - A))`` times the F quantile."""
    return a * (n**2 - 1) / (n * (n - a)) * stats.f.ppf(level, a, n - a)


@pytest.mark.parametrize("estimator", [AdaptivePCA, AdaptivePLS])
def test_a_model_pickled_before_the_wider_limits_learns_up_to_those_it_would_have(
    estimator: type, synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    """A model pickled before #1971 kept no limits to learn up to (99.9% at the default 95%).

    That of T2 is the limit for a new row, by hand; that of the SPE is the SPE limit the model has.
    """
    X, y = synthetic_pls_data
    model = estimator(n_components=2).fit(*((X,) if estimator is AdaptivePCA else (X, y)))
    expected = _new_row_t2_limit(0.999, 2, len(X))
    assert model._t2_learn_limit == pytest.approx(expected, rel=1e-10)
    del model._t2_learn_limit, model._spe_learn_limit_0
    kept = pickle.dumps(model)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the rows it learns from are new ones, so no kind of row is left to the default
        old = pickle.loads(kept)  # noqa: S301 - a model this test pickled
    assert old._t2_learn_limit == pytest.approx(expected, rel=1e-10)
    assert old._spe_learn_limit_0 == model._spe_limit_0


def test_a_pickled_soft_sensor_keeps_the_xx_of_the_rows_with_a_response(
    synthetic_pls_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Rows with no response part the two X'X (#1971): a restored model has both, and goes on as the original does.

    One X'X serves for both until then, as no row has come without a response.
    """
    X, y = synthetic_pls_data
    settings = {"forgetting_factor": 0.05, "update_when_out_of_control": True}
    model = AdaptivePLS(n_components=2, **settings).fit(X[:150], y[:150])
    model.update(X.iloc[150].to_numpy(), y.iloc[150].to_numpy())
    assert model._XtX_at_responses is model.XtX_
    for i in range(151, 160):
        model.update(X.iloc[i].to_numpy())
    assert not np.allclose(model._XtX_at_responses, model.XtX_, rtol=1e-3)
    restored = pickle.loads(pickle.dumps(model))  # noqa: S301 - a model this test pickled
    np.testing.assert_array_equal(restored._XtX_at_responses, model._XtX_at_responses)
    for one in (model, restored):
        one.update(X.iloc[160].to_numpy(), y.iloc[160].to_numpy())
    np.testing.assert_array_equal(restored._beta_scaled, model._beta_scaled)
