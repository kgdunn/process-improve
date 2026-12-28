"""Tests for the Trimmed Score Regression (TSR) PCA algorithm.

PCA's ``algorithm="tsr"`` branch (multivariate.methods._fit_tsr,
lines 464-524) handles missing data via Folch-Fortuny / DOI 10.1002/cem.750
and was previously uncovered.
"""

from __future__ import annotations

import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

from process_improve.multivariate.methods import PCA, MCUVScaler, SpecificationWarning
from tests._invariance import assert_unchanged


@pytest.fixture
def kamyr_with_missing() -> pd.DataFrame:
    """Load the Kamyr dataset, which contains missing values."""
    folder = pathlib.Path(__file__).parents[1] / "src" / "process_improve" / "datasets" / "multivariate"
    return pd.read_csv(folder / "kamyr.csv", index_col=None, header=None)


def test_pca_tsr_fits_with_missing_data(kamyr_with_missing: pd.DataFrame) -> None:
    """TSR algorithm should fit a PCA model on data with missing values."""
    x_mcuv = MCUVScaler().fit_transform(kamyr_with_missing)
    pca = PCA(n_components=2, algorithm="tsr")

    model = pca.fit(x_mcuv)
    assert model.algorithm_ == "tsr"
    assert model.has_missing_data_ is True

    # Loadings should still be (approximately) orthonormal.
    loadings = model.loadings_.values
    gram = loadings.T @ loadings
    assert np.allclose(gram, np.eye(gram.shape[0]), atol=1e-2)


def test_pca_tsr_records_iteration_metadata(kamyr_with_missing: pd.DataFrame) -> None:
    """The TSR fit should populate fitting_info_ with iteration count + timing."""
    x_mcuv = MCUVScaler().fit_transform(kamyr_with_missing)
    pca = PCA(n_components=2, algorithm="tsr").fit(x_mcuv)

    assert "iterations" in pca.fitting_info_
    assert "timing" in pca.fitting_info_
    assert pca.fitting_info_["iterations"] >= 1
    assert pca.fitting_info_["timing"] >= 0.0


def test_pca_tsr_explained_variance_increases_with_components(
    kamyr_with_missing: pd.DataFrame,
) -> None:
    """Cumulative R² across components should monotonically increase."""
    x_mcuv = MCUVScaler().fit_transform(kamyr_with_missing)
    pca = PCA(n_components=3, algorithm="tsr").fit(x_mcuv)

    r2_cum = list(pca.r2_cumulative_)
    assert all(r2_cum[i] <= r2_cum[i + 1] + 1e-9 for i in range(len(r2_cum) - 1))
    assert r2_cum[-1] <= 1.0 + 1e-6


def _blocks_with_gaps(units: float = 1.0) -> pd.DataFrame:
    """Fifty centered rows of eight columns on two directions, a quarter of the cells missing, in *units*."""
    rng = np.random.default_rng(1)
    full = rng.normal(size=(50, 2)) @ rng.normal(size=(2, 8)) + 0.2 * rng.normal(size=(50, 8))
    return MCUVScaler().fit_transform(pd.DataFrame(full).mask(rng.random(full.shape) < 0.25)) * units


@pytest.mark.parametrize("units", [1e-6, 1e-4, 7.0, 1e6])
def test_a_tsr_fit_does_not_depend_on_the_units_of_x(units: float) -> None:
    """The imputed cells' change is judged against the spread of the data, so other units take the same passes (#1986).

    It was judged in the units of X squared: in units of 1e-4 one pass met the tolerance, and the first two
    loadings were those of that pass, 3.9 degrees from the converged plane.
    """
    fits = {factor: PCA(n_components=2, algorithm="tsr").fit(_blocks_with_gaps(factor)) for factor in (1.0, units)}
    assert fits[units].fitting_info_["iterations"] == fits[1.0].fitting_info_["iterations"] > 1
    assert_unchanged(lambda u: fits[u].loadings_, 1.0, units, rtol=1e-7)
    assert_unchanged(lambda u: fits[u].scores_ / u, 1.0, units, rtol=1e-7, atol=1e-9)


def test_a_tsr_fit_takes_a_column_with_one_value_in_any_units() -> None:
    """A column with one observed value has no spread of its own, and adds none to what the change is judged against."""
    lone = np.where(np.arange(50) == 7, 1.0, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # that column has no variance
        fits = [
            PCA(n_components=2, algorithm="tsr").fit(_blocks_with_gaps(units).assign(lone=lone * units).to_numpy())
            for units in (1.0, 1e-5)
        ]
    assert fits[0].fitting_info_["iterations"] == fits[1].fitting_info_["iterations"] > 1
    np.testing.assert_allclose(fits[1].loadings_, fits[0].loadings_, atol=1e-7)


def test_a_tsr_fit_with_one_degree_of_freedom_stops_on_the_pass_worked_out_by_hand() -> None:
    """Two values in one column and one in the other leave one degree of freedom: the observed variance is 2 / 1.

    The columns share no row, so each missing cell takes its column's mean. That of ``a`` is 0. In ``b`` the two
    missing cells go from 0 towards the one value, 1, by a third of what is left on each pass: after pass k they
    are 1 - (2/3)**k, and the mean squared change of the three missing cells is 2/27 * (4/9)**(k - 1).
    """
    X = pd.DataFrame({"a": [-1.0, 1.0, np.nan], "b": [np.nan, np.nan, 1.0]})
    tol, variance = 0.002, 2.0
    passes = next(k for k in range(1, 50) if 2 / 27 * (4 / 9) ** (k - 1) <= tol * variance)
    assert passes == 5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # column b has no variance, and a mean far from 0
        model = PCA(n_components=2, algorithm="tsr", tol=tol).fit(X)
    assert model.fitting_info_["iterations"] == passes
    filled = model.scores_.to_numpy() @ model.loadings_.to_numpy().T  # two components hold two columns in full
    imputed = 1 - (2 / 3) ** passes
    np.testing.assert_allclose(filled, [[-1.0, imputed], [1.0, imputed], [0.0, 1.0]], atol=1e-12)


def test_a_tsr_fit_that_runs_out_of_passes_says_so() -> None:
    """Two passes are too few for these gaps: the fit warned nothing, where NIPALS does (#1986)."""
    block = _blocks_with_gaps()
    with pytest.warns(SpecificationWarning, match=r"^PCA TSR: .* maximum number of iterations \(2\).*not converge"):
        PCA(n_components=2, algorithm="tsr", max_iter=2).fit(block)
    needed = PCA(n_components=2, algorithm="tsr").fit(block).fitting_info_["iterations"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        PCA(n_components=2, algorithm="tsr", max_iter=needed).fit(block)  # it converges on the last pass allowed
        PCA(n_components=2, algorithm="tsr", max_iter=1).fit(block.fillna(0.0) - block.fillna(0.0).mean())
