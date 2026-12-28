"""Tests for the centering and scaling traps in the PLS API.

Three of these pin behavior that used to be silent:

* ``PLS(scale=False)`` fits no intercept, so an un-centered response makes every
  prediction wrong by roughly the response mean (A1);
* ``select_n_components(..., scale_inside_folds=True)`` re-standardizes inside
  each fold, which erases a scaling the caller applied deliberately (A3);
* ``sum(VIP ** 2)`` is exactly the number of X variables, so counting how many
  variables exceed VIP 1 describes the shape of the VIP distribution rather than
  the strength of any relationship (A6).
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import KFold

from process_improve.multivariate import ASCA, OPLS, PCA, PLS, vip
from process_improve.multivariate._common import SpecificationWarning, UncenteredDataWarning
from process_improve.multivariate._preprocessing import _looks_prescaled, _uncentred_columns, _warn_scaling_traps


@contextlib.contextmanager
def _numbers_only() -> Iterator[None]:
    """Silence the new SpecificationWarnings where the test is about the numbers."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SpecificationWarning)
        yield


@contextlib.contextmanager
def _no_specification_warning() -> Iterator[None]:
    """Turn a SpecificationWarning into a failure, for the quiet-path assertions."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", SpecificationWarning)
        yield


def _standardised_x(n_samples: int = 20, n_features: int = 5, seed: int = 0) -> pd.DataFrame:
    """Build a mean-0, unit-variance X block, so only the response offset varies below."""
    rng = np.random.default_rng(seed)
    columns = [chr(ord("a") + i) for i in range(n_features)]
    x = pd.DataFrame(rng.normal(size=(n_samples, n_features)), columns=columns)
    return (x - x.mean()) / x.std(ddof=1)


def _r2(observed: np.ndarray, predicted: np.ndarray) -> float:
    return float(1 - ((observed - predicted) ** 2).sum() / ((observed - observed.mean()) ** 2).sum())


class TestUncentredBlockWarning:
    """A1: ``scale=False`` fits no intercept, so an offset response is silently wrong."""

    def test_offset_response_warns(self) -> None:
        x = _standardised_x()
        y = pd.DataFrame({"y": 2 * x["a"] - x["b"] + 5.0})
        with pytest.warns(SpecificationWarning, match="fits no intercept"):
            PLS(n_components=2, scale=False).fit(x, y)

    def test_warning_names_the_symptom_and_the_block(self) -> None:
        x = _standardised_x()
        y = pd.DataFrame({"y": 2 * x["a"] - x["b"] + 5.0})
        with pytest.warns(SpecificationWarning) as record:
            PLS(n_components=2, scale=False).fit(x, y)
        message = str(record[0].message)
        # The symptom, not just the condition: a caller who only reads the first
        # sentence still learns that their R2 / Q2 cannot be believed.
        assert "Y block" in message
        assert "R2" in message
        assert "Q2" in message
        assert "'y'" in message

    def test_the_offset_really_does_destroy_r2(self) -> None:
        """The behavior the warning is about, pinned so the two cannot drift apart."""
        x = _standardised_x()
        truth = 2 * x["a"] - x["b"]
        scores = {}
        for offset in (0.0, 5.0):
            y = pd.DataFrame({"y": truth + offset})
            with _numbers_only():
                model = PLS(n_components=2, scale=False).fit(x, y)
            scores[offset] = _r2(y["y"].to_numpy(), np.asarray(model.predict(x)).ravel())
        assert scores[0.0] > 0.98
        assert scores[5.0] < -4.0

    def test_centred_blocks_do_not_warn(self) -> None:
        x = _standardised_x()
        y = pd.DataFrame({"y": 2 * x["a"] - x["b"]})
        with _no_specification_warning():
            PLS(n_components=2, scale=False).fit(x, y)

    def test_uncentred_x_block_warns(self) -> None:
        x = _standardised_x() + 4.0
        truth = 2 * x["a"] - x["b"]
        y = pd.DataFrame({"y": truth - truth.mean()})
        with pytest.warns(SpecificationWarning, match="X block"):
            PLS(n_components=2, scale=False).fit(x, y)

    def test_scale_true_never_warns_about_centring(self) -> None:
        """``scale=True`` centers both blocks itself, so the trap cannot be sprung."""
        x = _standardised_x() + 4.0
        y = pd.DataFrame({"y": 2 * x["a"] - x["b"] + 5.0})
        with _no_specification_warning():
            PLS(n_components=2, scale=True).fit(x, y)

    def test_small_offset_relative_to_spread_does_not_warn(self) -> None:
        """A mean well inside the noise costs almost no R2 and should stay quiet."""
        x = _standardised_x()
        y = pd.DataFrame({"y": 2 * x["a"] - x["b"] + 0.05})
        with _no_specification_warning():
            PLS(n_components=2, scale=False).fit(x, y)

    def test_constant_nonzero_column_warns(self) -> None:
        """A column with no spread at all cannot have been centered."""
        x = _standardised_x()
        x["constant"] = 3.0
        y = pd.DataFrame({"y": 2 * x["a"] - x["b"]})
        with pytest.warns(SpecificationWarning, match="X block"):
            PLS(n_components=2, scale=False).fit(x, y)

    def test_all_zero_column_does_not_warn(self) -> None:
        x = _standardised_x()
        x["zeros"] = 0.0
        y = pd.DataFrame({"y": 2 * x["a"] - x["b"]})
        with _no_specification_warning():
            PLS(n_components=2, scale=False).fit(x, y)


class TestTheRestOfTheFamily:
    """PCA and ``OPLS(scale=False)`` center nothing either, and said nothing (#1986)."""

    @staticmethod
    def _raw() -> pd.DataFrame:
        return _standardised_x(30).add([100.0, 50.0, 10.0, 5.0, 0.0])

    @pytest.mark.parametrize("algorithm", ["svd", "nipals", "tsr"])
    def test_pca_warns_of_a_raw_block(self, algorithm: str) -> None:
        """Its first component is the mean: an R2 of 0.99 on five columns that share nothing."""
        with pytest.warns(UncenteredDataWarning) as record:
            model = PCA(n_components=1, algorithm=algorithm).fit(self._raw())
        expected = (
            "PCA centers nothing, but column(s) 'a', 'b', 'c', 'd' of the X block have a mean that is large relative "
            "to their own spread. The consequence is not an error: the un-centered columns act as an uncontrolled "
            "constant term, so the loadings and R2 describe the offset rather than the variation around it. Center "
            "the block first (MCUVScaler().fit_transform(X), or X - X.mean()). Fitting un-centered on purpose? "
            "Filter the category UncenteredDataWarning."
        )
        assert [str(w.message) for w in record] == [expected]
        if algorithm == "tsr":  # its loadings come from the covariance, though its scores do not
            return
        assert model.r2_cumulative_.iloc[-1] > 0.99
        direction = np.array([100.0, 50.0, 10.0, 5.0, 0.0])
        assert abs(model.loadings_.iloc[:, 0] @ direction) / np.linalg.norm(direction) > 0.999

    def test_pca_is_quiet_on_a_centered_block_and_where_a_routine_of_the_package_fits_it(self) -> None:
        raw = self._raw()
        with warnings.catch_warnings():
            warnings.simplefilter("error", UncenteredDataWarning)
            PCA(n_components=1).fit(raw - raw.mean())
            PCA(n_components=1).fit(raw.mask(raw > raw.quantile(0.9)) - raw.mask(raw > raw.quantile(0.9)).mean())
            PCA.select_n_components(raw, max_components=2, cv=3, random_state=0)  # each fold is centered inside
            # ASCA fits a PCA to the matrix of each term, and that of a measured factor is not centered.
            ASCA(model="dose").fit(raw, pd.DataFrame({"dose": np.linspace(1.0, 2.0, len(raw))}, index=raw.index))

    @pytest.mark.parametrize("raw", [("Y",), ("X",), ("Y", "X")], ids=["y-alone", "x-alone", "y-then-x"])
    def test_opls_without_scaling_warns_of_each_raw_block(self, raw: tuple[str, ...]) -> None:
        """One message for each raw block, Y first, in full: which model, which columns, what follows, what to do."""
        x = self._raw()
        y = pd.DataFrame({"y": 2 * x["a"] - x["b"] + 5.0})
        with pytest.warns(UncenteredDataWarning) as record:
            OPLS(n_orthogonal_components=1, scale=False).fit(
                x if "X" in raw else x - x.mean(), y if "Y" in raw else y - y.mean()
            )
        head = "OPLS(scale=False) fits no intercept and centers nothing, but column(s) "
        middle = " have a mean that is large relative to their own spread. The consequence is not an error: "
        tail = (
            ". Center both blocks first (MCUVScaler().fit_transform(...), or X - X.mean()), or pass scale=True and "
            "let the model do it. Fitting un-centered on purpose? Filter the category UncenteredDataWarning."
        )
        columns = {"Y": "'y' of the Y block", "X": "'a', 'b', 'c', 'd' of the X block"}
        symptoms = {
            "Y": "every prediction is offset by roughly the response mean, so R2 and Q2 go large and negative and the "
            "fit reads as 'no relationship in this data' even when the relationship is strong",
            "X": "the un-centered columns act as an uncontrolled constant term, so the loadings and R2 describe the "
            "offset rather than the variation around it",
        }
        messages = [str(w.message) for w in record if w.category is UncenteredDataWarning]
        assert messages == [head + columns[block] + middle + symptoms[block] + tail for block in raw]

    def test_opls_is_quiet_where_it_centers_the_blocks_or_is_given_them_centered(self) -> None:
        x = self._raw()
        y = pd.DataFrame({"y": 2 * x["a"] - x["b"] + 5.0})
        with warnings.catch_warnings():
            warnings.simplefilter("error", UncenteredDataWarning)
            OPLS(n_orthogonal_components=1).fit(x, y)
            OPLS(n_orthogonal_components=1, scale=False).fit(x - x.mean(), y - y.mean())


@pytest.mark.parametrize("units", [1.0, 1e-160, 1e160, 1e-300])
def test_uncentred_columns_are_found_in_any_units(units: float) -> None:
    """The floors are relative to each column, so a change of units changes no flag (#1149)."""
    rng = np.random.default_rng(0)
    x = pd.DataFrame(
        {
            "a": 5.0 + rng.standard_normal(20),  # offset well beyond the spread
            "b": np.full(20, 3.0),  # constant, not zero
            "c": rng.standard_normal(20) - 0.01,  # centred within its noise
            "d": np.zeros(20),  # constant zero is already centred
        }
    )
    assert _uncentred_columns(x * units) == ["a", "b"]


class TestUncentredWarningOptOut:
    """A deliberate un-centered fit needs a narrower escape than silencing the category."""

    @staticmethod
    def _offset_blocks() -> tuple[pd.DataFrame, pd.DataFrame]:
        x = _standardised_x()
        return x, pd.DataFrame({"y": 2 * x["a"] - x["b"] + 5.0})

    def test_warning_is_its_own_class_under_the_parent(self) -> None:
        """Filters and ``pytest.warns`` written against the parent keep matching."""
        assert issubclass(UncenteredDataWarning, SpecificationWarning)
        x, y = self._offset_blocks()
        with pytest.warns(UncenteredDataWarning, match="fits no intercept"):
            PLS(n_components=2, scale=False).fit(x, y)

    def test_flag_silences_the_warning_under_simplefilter_error(self) -> None:
        """The reported symptom: ``filterwarnings = error`` turned the warning into a fit failure."""
        x, y = self._offset_blocks()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            PLS(n_components=2, scale=False, warn_on_uncentered=False).fit(x, y)

    def test_flag_does_not_silence_other_specification_warnings(self) -> None:
        """What blanket suppression costs: a second, unrelated warning from the same fit."""
        x, y = self._offset_blocks()
        with pytest.warns(SpecificationWarning, match="more than can be computed") as record:
            PLS(n_components=40, scale=False, warn_on_uncentered=False).fit(x, y)
        assert not [w for w in record if issubclass(w.category, UncenteredDataWarning)]

    def test_category_filter_is_the_wider_opt_out(self) -> None:
        """For callers who cannot reach the constructor, e.g. a model built by other code."""
        x, y = self._offset_blocks()
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("error")
            warnings.simplefilter("ignore", UncenteredDataWarning)
            with pytest.warns(SpecificationWarning, match="more than can be computed"):
                PLS(n_components=40, scale=False).fit(x, y)
        assert not [w for w in record if issubclass(w.category, UncenteredDataWarning)]

    def test_flag_changes_only_the_warning_never_the_fit(self) -> None:
        """Opting out must not quietly center the data or otherwise move the numbers."""
        x, y = self._offset_blocks()
        with _numbers_only():
            loud = PLS(n_components=2, scale=False).fit(x, y)
        quiet = PLS(n_components=2, scale=False, warn_on_uncentered=False).fit(x, y)
        np.testing.assert_allclose(
            np.asarray(loud.predict(x), dtype=float),
            np.asarray(quiet.predict(x), dtype=float),
        )

    def test_flag_is_a_no_op_when_scale_is_true(self) -> None:
        """``scale=True`` centers both blocks itself, so there is nothing to opt out of."""
        x, y = self._offset_blocks()
        with _no_specification_warning():
            PLS(n_components=2, scale=True, warn_on_uncentered=False).fit(x, y)

    def test_flag_survives_get_params_and_clone(self) -> None:
        """It has to reach a fit that a Pipeline or a grid search constructs."""
        model = PLS(n_components=2, scale=False, warn_on_uncentered=False)
        assert model.get_params()["warn_on_uncentered"] is False
        x, y = self._offset_blocks()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            clone(model).fit(x, y)

    def test_default_stays_on(self) -> None:
        """The warning is correct; the opt-out is opt-in."""
        assert PLS(n_components=2).get_params()["warn_on_uncentered"] is True

    def test_message_points_at_the_flag(self) -> None:
        """A caller who hits this by surprise should not have to search for the remedy."""
        x, y = self._offset_blocks()
        with pytest.warns(UncenteredDataWarning) as record:
            PLS(n_components=2, scale=False).fit(x, y)
        assert "warn_on_uncentered=False" in str(record[0].message)


class TestPreScaledInsideFoldsWarning:
    """A3: in-fold re-standardization erases a scaling the caller chose deliberately."""

    @staticmethod
    def _blocks() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        rng = np.random.default_rng(0)
        raw = pd.DataFrame(
            rng.lognormal(size=(40, 8)) * (10.0 ** np.arange(8)),
            columns=[f"v{i}" for i in range(8)],
        )
        y = pd.DataFrame({"y": raw["v0"] * 2 + rng.normal(scale=0.5, size=40)})
        y = y - y.mean()
        autoscale = (raw - raw.mean()) / raw.std(ddof=1)
        pareto = (raw - raw.mean()) / np.sqrt(raw.std(ddof=1))
        return raw, autoscale, pareto, y

    def test_prescaled_x_warns(self) -> None:
        _raw, autoscale, _pareto, y = self._blocks()
        cv = KFold(n_splits=5, shuffle=True, random_state=0)
        with pytest.warns(SpecificationWarning, match="already centered and unit-variance"):
            PLS.select_n_components(autoscale, y, cv=cv, max_components=4, scale_inside_folds=True)

    def test_raw_x_does_not_warn(self) -> None:
        raw, _autoscale, _pareto, y = self._blocks()
        cv = KFold(n_splits=5, shuffle=True, random_state=0)
        with _no_specification_warning():
            PLS.select_n_components(raw, y, cv=cv, max_components=4, scale_inside_folds=True)

    def test_two_deliberate_scalings_are_indistinguishable_inside_folds(self) -> None:
        """The behavior the warning is about: identical RMSECV from different scalings.

        Without in-fold scaling the two stay apart only for a model that does not scale
        itself: a ``PLS(scale=True)`` autoscales each training fold on its own, and its
        held-out predictions are now read in its own space (#1027).
        """
        _raw, autoscale, pareto, y = self._blocks()
        cv = KFold(n_splits=5, shuffle=True, random_state=0)
        with _numbers_only():
            rmsecv = {
                name: float(
                    np.asarray(
                        PLS.select_n_components(block, y, cv=cv, max_components=4, scale_inside_folds=True)["rmsecv"]
                    ).ravel()[0]
                )
                for name, block in (("autoscale", autoscale), ("pareto", pareto))
            }
            unscaled = {
                name: float(
                    np.asarray(
                        PLS.select_n_components(
                            block, y, cv=cv, max_components=4, scale_inside_folds=False, scale=False
                        )["rmsecv"]
                    ).ravel()[0]
                )
                for name, block in (("autoscale", autoscale), ("pareto", pareto))
            }
        assert np.isclose(rmsecv["autoscale"], rmsecv["pareto"])
        assert not np.isclose(unscaled["autoscale"], unscaled["pareto"])


class TestPreScaledInsideFoldsWarningPCA:
    """A3 for PCA: ``PCA.select_n_components`` carries the same two warnings as PLS."""

    _EQUAL_SPREADS = np.full(8, 25.0)
    _UNEQUAL_SPREADS = np.array([0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0])

    @staticmethod
    def _blocks(column_spreads: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Raw, autoscaled and Pareto-scaled views of one low-rank block.

        Each raw column is given exactly the spread requested. With equal spreads
        the Pareto block is the autoscaled block times one constant, so the two
        in-fold standardized matrices are identical cell for cell and the collapse
        can be pinned exactly. With unequal spreads the two scalings weight the
        columns differently, which is what a caller comparing them wants to see.
        """
        rng = np.random.default_rng(0)
        scores = rng.normal(size=(40, 2)) * np.array([6.0, 3.0])
        loadings = rng.normal(size=(2, 8))
        raw = pd.DataFrame(scores @ loadings + 0.3 * rng.normal(size=(40, 8)), columns=[f"v{i}" for i in range(8)])
        raw = (raw - raw.mean()) / raw.std(ddof=1) * column_spreads + 100.0
        autoscale = (raw - raw.mean()) / raw.std(ddof=1)
        pareto = (raw - raw.mean()) / np.sqrt(raw.std(ddof=1))
        return raw, autoscale, pareto

    @staticmethod
    def _q2_curve(block: pd.DataFrame, *, scale_inside_folds: bool) -> np.ndarray:
        result = PCA.select_n_components(
            block, max_components=4, cv=5, random_state=0, scale_inside_folds=scale_inside_folds
        )
        return result["q2"].to_numpy()

    def test_prescaled_x_warns(self) -> None:
        _raw, autoscale, _pareto = self._blocks(self._UNEQUAL_SPREADS)
        with pytest.warns(SpecificationWarning, match="already centered and unit-variance"):
            PCA.select_n_components(autoscale, max_components=4, cv=5, random_state=0)

    def test_scale_inside_folds_false_warns(self) -> None:
        _raw, autoscale, _pareto = self._blocks(self._UNEQUAL_SPREADS)
        with pytest.warns(SpecificationWarning, match="leaks"):
            PCA.select_n_components(autoscale, max_components=4, cv=5, random_state=0, scale_inside_folds=False)

    def test_raw_x_does_not_warn(self) -> None:
        raw, _autoscale, _pareto = self._blocks(self._UNEQUAL_SPREADS)
        with _no_specification_warning():
            PCA.select_n_components(raw, max_components=4, cv=5, random_state=0)

    def test_two_deliberate_scalings_collapse_inside_folds(self) -> None:
        """The behavior the warning is about: in-fold standardization undoes the caller's scaling.

        With equal column spreads the Pareto block is a constant multiple of the
        autoscaled one, so the in-fold standardized matrices coincide exactly and
        so do the Q2 curves. The same two blocks with unequal spreads are told
        apart only when the folds leave the caller's scaling alone.
        """
        _raw, autoscale, pareto = self._blocks(self._EQUAL_SPREADS)
        with _numbers_only():
            inside = [self._q2_curve(block, scale_inside_folds=True) for block in (autoscale, pareto)]
        np.testing.assert_allclose(inside[0], inside[1], rtol=1e-10)

        _raw, autoscale, pareto = self._blocks(self._UNEQUAL_SPREADS)
        with _numbers_only():
            kept = [self._q2_curve(block, scale_inside_folds=False) for block in (autoscale, pareto)]
        assert not np.allclose(kept[0], kept[1])


class TestVipNormalisation:
    """A6: VIP is normalized so its mean square is exactly 1."""

    @pytest.mark.parametrize("n_components", [1, 2, 3])
    def test_sum_of_squared_vip_equals_n_features(self, n_components: int) -> None:
        x = _standardised_x()
        y = pd.DataFrame({"y": 2 * x["a"] - x["b"]})
        model = PLS(n_components=n_components, scale=False).fit(x, y)
        scores = vip(model)
        assert float((scores**2).sum()) == pytest.approx(x.shape[1])

    def test_exceedance_count_barely_responds_to_permuting_the_response(self) -> None:
        """Why an exceedance count is not a test statistic: the null looks like the data."""
        x = _standardised_x(n_samples=30, n_features=8)
        y = pd.DataFrame({"y": 2 * x["a"] - x["b"]})
        observed = int((vip(PLS(n_components=2, scale=False).fit(x, y)) > 1.0).sum())

        rng = np.random.default_rng(0)
        null_counts = []
        for _ in range(50):
            permuted = pd.DataFrame(y.to_numpy()[rng.permutation(len(y))], index=y.index, columns=y.columns)
            null_counts.append(int((vip(PLS(n_components=2, scale=False).fit(x, permuted)) > 1.0).sum()))
        # The observed count sits inside the null's range, so a test built on it
        # cannot separate signal from noise even though the signal here is strong.
        assert min(null_counts) <= observed <= max(null_counts)


class TestPreScaledDetection:
    """Direct tests of the helper the A3 warning is built on."""

    def test_a_standardised_block_is_recognised(self) -> None:
        assert _looks_prescaled(_standardised_x())

    def test_a_ddof_zero_scaling_still_counts_as_standardised(self) -> None:
        """Off by sqrt(n / (n - 1)), 2.6% at n=20, which is inside the tolerance."""
        raw = _standardised_x()
        assert _looks_prescaled((raw - raw.mean()) / raw.std(ddof=0))

    def test_a_raw_block_is_not(self) -> None:
        assert not _looks_prescaled(_standardised_x() * 100 + 50)

    def test_an_all_constant_block_carries_no_evidence_either_way(self) -> None:
        """No column has spread, so there is nothing to judge; the answer is False."""
        assert not _looks_prescaled(pd.DataFrame({"a": [2.0, 2.0, 2.0], "b": [0.0, 0.0, 0.0]}))

    def test_a_constant_column_alongside_standardised_ones_is_ignored(self) -> None:
        block = _standardised_x()
        block["constant"] = 7.0
        assert _looks_prescaled(block)

    def test_the_mean_tolerance_includes_its_edge(self) -> None:
        """A column whose mean is exactly 0.05 still counts as centered.

        The four values sum to exactly 0.2 in floating point, so their mean is exactly 0.05, and
        their deviations 1.5, -0.5, -0.5, -0.5 give a sample standard deviation of exactly 1.
        """
        column = [1.55, -0.45, -0.45, -0.4500000000000001]
        assert np.mean(column) == 0.05
        assert np.std(column, ddof=1) == 1.0
        assert _looks_prescaled(pd.DataFrame({"edge": column}))

    def test_each_criterion_is_needed_on_its_own(self) -> None:
        """Centered but with sd 1.2, or unit variance but with mean 0.1: neither is standardized."""
        block = _standardised_x()
        assert not _looks_prescaled(block * 1.2)
        assert not _looks_prescaled(block + 0.1)

    def test_numbers_held_as_objects_and_an_empty_column(self) -> None:
        """Object-dtype numbers are read as numbers; an all-missing column is skipped without a RuntimeWarning."""
        block = _standardised_x().astype(object)
        block["empty"] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert _looks_prescaled(block)


class TestUncentredColumns:
    """Direct tests of the helper the A1 warning is built on: ``|mean| / sd`` against 0.5."""

    def test_the_ratio_is_strict_and_set_at_one_half(self) -> None:
        """4, 0, 0, 0 has mean 1 and sd exactly 2: on the line, not over it. 4.4, 0.4, 0.4, 0.4 is at 0.7."""
        block = pd.DataFrame({"on_the_line": [4.0, 0.0, 0.0, 0.0], "over": [4.4, 0.4, 0.4, 0.4]})
        assert _uncentred_columns(block) == ["over"]

    def test_tiny_values_are_judged_in_their_own_units(self) -> None:
        """No absolute floor: near the bottom of the float range a column is read as at any size (#1149).

        The column 2**-510, 0, 2**-511 has mean and sample sd both 2**-511, so its mean is twice the 0.5
        ratio, as it would be at 2, 0, 1. A constant column is reported unless it is 0, however small.
        """
        tiny = 2.0**-511
        block = pd.DataFrame(
            {
                "spread_at_the_edge": [2.0 * tiny, 0.0, tiny],
                "constant_at_the_edge": [tiny, tiny, tiny],
                "subnormal_constant": [5e-324] * 3,
                "zero": [0.0] * 3,
                "holds_inf": [np.inf, 1.0, 2.0],
                "empty": [np.nan] * 3,
                "one_value": [np.nan, np.nan, 2.0],
                "one_zero": [np.nan, np.nan, 0.0],
            }
        )
        expected = ["spread_at_the_edge", "constant_at_the_edge", "subnormal_constant", "one_value"]
        assert _uncentred_columns(block) == expected

    def test_a_nullable_column_reads_pd_na_as_missing(self) -> None:
        """pd.NA in a nullable column is a missing value, as the estimators read it; it raised TypeError (#1081)."""
        block = pd.DataFrame({"centred": [4.0, 0.0, -4.0, 0.0], "over": [4.4, 0.4, 0.4, 0.4]}).astype("Float64")
        block.iloc[1, 0] = pd.NA
        block.iloc[3, 1] = pd.NA
        floats = block.astype(float)
        assert _uncentred_columns(block) == _uncentred_columns(floats) == ["over"]
        assert _looks_prescaled(block) is _looks_prescaled(floats) is False


class TestScalingTrapMessages:
    """The full text of both warnings, and that they are not attributed to the helper that raises them."""

    def test_the_leak_warning(self) -> None:
        with pytest.warns(SpecificationWarning) as record:
            _warn_scaling_traps(_standardised_x(), scale_inside_folds=False, fold="CV fold", metric="RMSECV")
        assert len(record) == 1
        assert str(record[0].message) == (
            "scale_inside_folds=False leaks centering/scaling estimated on the full dataset into every CV fold, "
            "making the reported RMSECV optimistic. The default scale_inside_folds=True is preferred."
        )
        assert not record[0].filename.endswith("_preprocessing.py")

    def test_the_prescaled_warning(self) -> None:
        with pytest.warns(SpecificationWarning) as record:
            _warn_scaling_traps(_standardised_x(), scale_inside_folds=True, fold="element-fold", metric="PRESS")
        assert len(record) == 1
        assert str(record[0].message) == (
            "X is already centered and unit-variance scaled, so scale_inside_folds=True is not protecting you "
            "from leakage: it re-standardizes inside every element-fold and overwrites the scaling you chose. "
            "Two deliberately different scalings (say autoscale versus Pareto) collapse onto the same "
            "standardized model this way, so a comparison of their PRESS reflects only the units the blocks "
            "arrived in, never which scaling suits the data. Pass the raw, unscaled X and let the folds scale "
            "it, or keep your own scaling and set scale_inside_folds=False (accepting the optimism that flag "
            "warns about)."
        )
        assert not record[0].filename.endswith("_preprocessing.py")

    def test_a_raw_block_scaled_inside_the_folds_is_quiet(self) -> None:
        with _no_specification_warning():
            _warn_scaling_traps(_standardised_x() * 3 + 1, scale_inside_folds=True, fold="CV fold", metric="RMSECV")
