"""Tests for ``Resampler`` in ``process_improve.multivariate.methods``.

The Resampler class supports jackknife, bootstrap, and fractional
resampling against any ``BaseEstimator``-derived estimator that takes a
``DataFrameDict`` as its training data. We use a tiny stub estimator
here so the resampling loops finish in a fraction of a second.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

from process_improve.multivariate.methods import DataFrameDict, Resampler

# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


class _StubEstimator(BaseEstimator):
    """Trivial sklearn-compatible estimator that records the train-set size."""

    def __init__(self, dummy: int = 1) -> None:
        # Required by sklearn's clone(): every constructor parameter must be
        # an instance attribute with the same name.
        self.dummy = dummy

    def fit(self, X: DataFrameDict, y: object | None = None) -> _StubEstimator:  # noqa: ARG002
        self.n_train_samples_ = len(X)
        return self


def _accessor(estimator: _StubEstimator) -> dict[str, float]:
    """Return a small dict of numeric parameters for one resample."""
    rng = np.random.default_rng(estimator.n_train_samples_)
    return {
        "n": float(estimator.n_train_samples_),
        "noise_a": float(rng.normal()),
        "noise_b": float(rng.normal()),
    }


class _RowsEstimator(BaseEstimator):
    """Records the row labels of the F block it is fitted on."""

    def __init__(self, dummy: int = 1) -> None:
        self.dummy = dummy

    def fit(self, X: DataFrameDict, y: object | None = None) -> _RowsEstimator:  # noqa: ARG002
        self.rows_ = X["F"]["main"].index.tolist()
        return self


def _rows(estimator: _RowsEstimator) -> list[int]:
    return estimator.rows_


def _noisy_accessor(estimator: _RowsEstimator) -> dict[str, float]:
    """Variant of _accessor whose noise is seeded by the rows each fit drew, so it varies from fit to fit -
    needed for ridgeplot's KDE which fails when any column is constant.
    """
    rng = np.random.default_rng(estimator.rows_)
    return {
        "noise_a": float(rng.normal()),
        "noise_b": float(rng.normal()),
        "noise_c": float(rng.normal()),
    }


@pytest.fixture
def tiny_dfd() -> DataFrameDict:
    """Build a DataFrameDict with 10 samples across F, Z, and Y blocks."""
    n = 10
    rng = np.random.default_rng(0)
    f_block = {"main": pd.DataFrame(rng.standard_normal((n, 2)), columns=["f1", "f2"])}
    z_block = {"conds": pd.DataFrame(rng.standard_normal((n, 1)), columns=["z1"])}
    y_block = {"out": pd.DataFrame(rng.standard_normal((n, 1)), columns=["y1"])}
    return DataFrameDict({"F": f_block, "Z": z_block, "Y": y_block})


# ---------------------------------------------------------------------------
# Constructor validation
# ---------------------------------------------------------------------------


class TestResamplerInit:
    def test_estimator_must_be_base_estimator(self, tiny_dfd: DataFrameDict) -> None:
        with pytest.raises(TypeError, match=r"^estimator must be a BaseEstimator instance\.$"):
            Resampler(estimator="not-an-estimator", x=tiny_dfd, accessor=_accessor)  # type: ignore[arg-type]

    def test_x_must_be_dataframe_dict(self) -> None:
        with pytest.raises(
            TypeError,
            match=r"^x must be a DataFrameDict instance \(TPLS\) or a BlockSet instance \(multi-block\); got dict\. "
            r"Wrap a plain dict\[str, DataFrame\] in BlockSet\(\.\.\.\)\.$",
        ):
            Resampler(estimator=_StubEstimator(), x={}, accessor=_accessor)  # type: ignore[arg-type]

    def test_accessor_must_be_callable(self, tiny_dfd: DataFrameDict) -> None:
        with pytest.raises(TypeError, match=r"^accessor must be a callable function\.$"):
            Resampler(estimator=_StubEstimator(), x=tiny_dfd, accessor="not-a-callable")  # type: ignore[arg-type]

    @pytest.mark.parametrize("rounds", [1, 2])
    def test_mutually_exclusive_flags_rejected(self, tiny_dfd: DataFrameDict, rounds: int) -> None:
        """One bootstrap round is a bootstrap request too; the message is one sentence pair, not a tuple."""
        with pytest.raises(
            ValueError,
            match=r"^`use_jackknife`, `bootstrap_rounds`, and `fraction_excluded` are mutually exclusive\. "
            r"Set only one of them\.$",
        ):
            Resampler(
                estimator=_StubEstimator(),
                x=tiny_dfd,
                accessor=_accessor,
                use_jackknife=True,
                bootstrap_rounds=rounds,
                fraction_excluded=0.2,
            )

    @pytest.mark.parametrize(
        "settings",
        [{"bootstrap_rounds": 2}, {"fraction_excluded": 0.2}],
        ids=["jackknife-and-bootstrap", "jackknife-and-fractional"],
    )
    def test_two_of_the_three_settings_are_accepted(self, tiny_dfd: DataFrameDict, settings: dict) -> None:
        """Only all three together are refused; with two, the jackknife takes precedence."""
        r = Resampler(estimator=_StubEstimator(), x=tiny_dfd, accessor=_accessor, use_jackknife=True, **settings)
        r.resample(show_progress=False)
        assert [p["n"] for p in r.parameters] == [9.0] * 10

    def test_a_new_resampler_holds_no_resamples_and_keeps_its_seed(self, tiny_dfd: DataFrameDict) -> None:
        generator = np.random.default_rng(3)
        for seed in (42, generator):
            r = Resampler(estimator=_StubEstimator(), x=tiny_dfd, accessor=_accessor, random_state=seed)
            assert r.parameters == []
            assert r.n_resamples == 0
            assert r.random_state is seed


# ---------------------------------------------------------------------------
# resample() dispatch
# ---------------------------------------------------------------------------


class TestResamplerDispatch:
    def test_resample_default_is_jackknife(self, tiny_dfd: DataFrameDict) -> None:
        r = Resampler(estimator=_StubEstimator(), x=tiny_dfd, accessor=_accessor)
        r.resample(show_progress=False)
        # Jackknife runs once per sample.
        assert r.n_resamples == len(tiny_dfd)

    def test_resample_dispatch_to_bootstrap(self, tiny_dfd: DataFrameDict) -> None:
        r = Resampler(
            estimator=_StubEstimator(),
            x=tiny_dfd,
            accessor=_accessor,
            use_jackknife=False,
            bootstrap_rounds=4,
            random_state=0,
        )
        r.resample(show_progress=False)
        assert r.n_resamples == 4

    def test_resample_dispatch_to_fractional(self, tiny_dfd: DataFrameDict) -> None:
        r = Resampler(
            estimator=_StubEstimator(),
            x=tiny_dfd,
            accessor=_accessor,
            use_jackknife=False,
            fraction_excluded=0.5,
            random_state=0,
        )
        r.resample(show_progress=False)
        # fractional runs len(x) iterations.
        assert r.n_resamples == len(tiny_dfd)

    def test_resample_with_no_method_raises(self, tiny_dfd: DataFrameDict) -> None:
        r = Resampler(
            estimator=_StubEstimator(),
            x=tiny_dfd,
            accessor=_accessor,
            use_jackknife=False,
        )
        with pytest.raises(ValueError, match=r"^Either use_jackknife or bootstrap_rounds must be set\.$"):
            r.resample(show_progress=False)

    def test_one_bootstrap_round_is_a_bootstrap(self, tiny_dfd: DataFrameDict) -> None:
        r = Resampler(
            estimator=_StubEstimator(),
            x=tiny_dfd,
            accessor=_accessor,
            use_jackknife=False,
            bootstrap_rounds=1,
            random_state=0,
        )
        r.resample(show_progress=False)
        assert r.n_resamples == 1
        assert r.parameters[0]["n"] == 10.0

    @pytest.mark.parametrize(
        ("rows", "settings", "method"),
        [
            (0, {}, "jackknife"),
            (10, {"use_jackknife": False, "bootstrap_rounds": 0}, "bootstrap"),
            (0, {"use_jackknife": False, "fraction_excluded": 0.2}, "fractional"),
        ],
        ids=["jackknife-of-no-rows", "bootstrap-of-no-rounds", "fractional-of-no-rows"],
    )
    def test_a_resampling_that_yields_nothing_is_refused(self, rows: int, settings: dict, method: str) -> None:
        """No rows to leave out, or no rounds to draw, leaves nothing to summarize, and the error says so."""
        x = DataFrameDict({"F": {"main": pd.DataFrame(np.zeros((rows, 2)), columns=["f1", "f2"])}})
        r = Resampler(estimator=_StubEstimator(), x=x, accessor=_accessor, **settings)
        with pytest.raises(ValueError, match=r"^No resamples were generated\. Check your data and parameters\.$"):
            getattr(r, method)(show_progress=False)


# ---------------------------------------------------------------------------
# Individual resampling methods
# ---------------------------------------------------------------------------


class TestResamplerMethods:
    def test_jackknife_size_n_minus_1(self, tiny_dfd: DataFrameDict) -> None:
        r = Resampler(estimator=_StubEstimator(), x=tiny_dfd, accessor=_accessor)
        r.jackknife(show_progress=False)
        # Each jackknife fit holds out exactly one sample.
        assert all(p["n"] == len(tiny_dfd) - 1 for p in r.parameters)

    def test_bootstrap_uses_full_sample_size(self, tiny_dfd: DataFrameDict) -> None:
        r = Resampler(
            estimator=_StubEstimator(),
            x=tiny_dfd,
            accessor=_accessor,
            use_jackknife=False,
            bootstrap_rounds=3,
            random_state=0,
        )
        r.bootstrap(show_progress=False)
        # Each bootstrap fit sees a sample of size n (with replacement).
        assert all(p["n"] == len(tiny_dfd) for p in r.parameters)
        assert r.n_resamples == 3

    def test_fractional_excludes_correct_fraction(self, tiny_dfd: DataFrameDict) -> None:
        r = Resampler(
            estimator=_StubEstimator(),
            x=tiny_dfd,
            accessor=_accessor,
            use_jackknife=False,
            fraction_excluded=0.5,
            random_state=0,
        )
        r.fractional(show_progress=False)
        assert [p["n"] for p in r.parameters] == [5.0] * 10

    @pytest.mark.parametrize(
        ("fraction", "left_out"),
        [(0.01, 1), (0.1, 1), (0.2, 2), (0.3, 3), (0.4, 4), (0.5, 5), (0.51, 5), (0.7, 7), (0.9, 9), (0.99, 9)],
    )
    def test_fractional_leaves_out_the_fraction_asked_for(
        self, tiny_dfd: DataFrameDict, fraction: float, left_out: int
    ) -> None:
        """Of 10 rows, ``round(10 * fraction)`` are left out, at least one and at most nine; each other is kept once.

        It was one of ``int(1 / fraction)`` groups: 4 rows at 0.3, 5 at 0.4, and all ten above 0.5.
        """
        r = Resampler(
            estimator=_RowsEstimator(),
            x=tiny_dfd,
            accessor=_rows,
            use_jackknife=False,
            fraction_excluded=fraction,
            random_state=0,
        )
        r.fractional(show_progress=False)
        assert r.n_resamples == 10
        for rows in r.parameters:
            assert len(rows) == 10 - left_out
            assert rows == sorted(set(rows))
        assert len({tuple(rows) for rows in r.parameters}) > 1  # drawn afresh for each fit

    def test_fractional_draws_the_rows_it_drew_before(self, tiny_dfd: DataFrameDict) -> None:
        """Where the number left out was right before, a seed still leaves out the same rows."""
        r = Resampler(
            estimator=_RowsEstimator(),
            x=tiny_dfd,
            accessor=_rows,
            use_jackknife=False,
            fraction_excluded=0.2,
            random_state=3,
        )
        r.fractional(show_progress=False)
        rng = np.random.default_rng(3)
        for rows in r.parameters:
            order = np.arange(10)
            rng.shuffle(order)
            assert rows == sorted(order[2:].tolist())

    @pytest.mark.parametrize("fraction", [0.0, 1.0, 1.5, -0.2, float("nan")])
    def test_a_fraction_outside_zero_to_one_is_refused(self, tiny_dfd: DataFrameDict, fraction: float) -> None:
        """Leaving out no row resamples nothing, and leaving out every row leaves nothing to fit."""
        r = Resampler(
            estimator=_StubEstimator(), x=tiny_dfd, accessor=_accessor, use_jackknife=False, fraction_excluded=fraction
        )
        with pytest.raises(
            ValueError,
            match=r"^`fraction_excluded` must be in the open interval \(0, 1\) to perform fractional resampling, "
            rf"got {fraction}\.$",
        ):
            r.fractional(show_progress=False)


# ---------------------------------------------------------------------------
# Progress bars
# ---------------------------------------------------------------------------


class TestProgress:
    """tqdm writes each bar to stderr, named for the method, unless show_progress is False."""

    @pytest.mark.parametrize(
        ("settings", "label", "count"),
        [
            ({}, "Jackknife Resampling", "10/10"),
            ({"use_jackknife": False, "bootstrap_rounds": 3}, "Bootstrap Resampling", "3/3"),
            ({"use_jackknife": False, "fraction_excluded": 0.5}, "Fractional Resampling", "10/10"),
        ],
        ids=["jackknife", "bootstrap", "fractional"],
    )
    def test_a_bar_by_default_and_none_when_asked(
        self,
        tiny_dfd: DataFrameDict,
        capsys: pytest.CaptureFixture[str],
        settings: dict,
        label: str,
        count: str,
    ) -> None:
        r = Resampler(estimator=_StubEstimator(), x=tiny_dfd, accessor=_accessor, random_state=0, **settings)
        r.resample()
        err = capsys.readouterr().err
        assert f"{label}: 100%" in err
        assert count in err

        r.resample(show_progress=False)
        assert capsys.readouterr().err == ""


# ---------------------------------------------------------------------------
# Reproducibility (ENG-08 / SEC-21 sub-item 9)
# ---------------------------------------------------------------------------


def _train_size_index(parameters: list[dict[str, float]]) -> list[float]:
    """Stable signature of a resample sequence: the per-iteration n.

    For bootstrap the n is always len(x), so we use the ``noise_a`` /
    ``noise_b`` values that ``_accessor`` derives from
    ``n_train_samples_`` -- not strictly an RNG signature, but for the
    purposes of "did the RNG produce the same sequence" we need the
    *RNG's* choices to match. We compare the index sequence drawn by
    each resample call instead by hooking ``Resampler._rng`` and
    asking for an explicit sequence.

    The strict reproducibility test below sidesteps the accessor
    entirely by comparing the RNG's first draws.
    """
    return [p["n"] for p in parameters]


class TestResamplerReproducibility:
    """``random_state`` is the public contract for reproducible resamples.

    Required by the ENG-08 reproducibility contract
    (``docs/development/reproducibility.rst``) and tracked as SEC-21
    sub-item 9 (#270).
    """

    def test_same_int_seed_gives_identical_bootstrap_indices(self, tiny_dfd: DataFrameDict) -> None:
        # Build two independent Resamplers with the same integer seed
        # and run bootstrap; the per-iteration index draws must match.
        rng_a = np.random.default_rng(42)
        rng_b = np.random.default_rng(42)

        # Compare a few draws from each: the helper resolves an int to
        # a fresh default_rng(int), so the two sequences must match.
        first = [rng_a.choice(10, size=10, replace=True).tolist() for _ in range(5)]
        second = [rng_b.choice(10, size=10, replace=True).tolist() for _ in range(5)]
        assert first == second, "Sanity: default_rng(42) is reproducible across instances."

        # Now repeat through the Resampler interface.
        r_a = Resampler(
            estimator=_StubEstimator(),
            x=tiny_dfd,
            accessor=_accessor,
            use_jackknife=False,
            bootstrap_rounds=5,
            random_state=42,
        )
        r_b = Resampler(
            estimator=_StubEstimator(),
            x=tiny_dfd,
            accessor=_accessor,
            use_jackknife=False,
            bootstrap_rounds=5,
            random_state=42,
        )
        r_a.bootstrap(show_progress=False)
        r_b.bootstrap(show_progress=False)
        # Same seed -> identical parameters list.
        assert r_a.parameters == r_b.parameters

    def test_different_seeds_give_different_sequences(self, tiny_dfd: DataFrameDict) -> None:
        # We use the same accessor and 10 bootstrap rounds so the chance
        # of two different seeds coincidentally producing the same
        # noise_a / noise_b sequence is negligible.
        r_a = Resampler(
            estimator=_RowsEstimator(),
            x=tiny_dfd,
            accessor=_noisy_accessor,
            use_jackknife=False,
            bootstrap_rounds=10,
            random_state=0,
        )
        r_b = Resampler(
            estimator=_RowsEstimator(),
            x=tiny_dfd,
            accessor=_noisy_accessor,
            use_jackknife=False,
            bootstrap_rounds=10,
            random_state=1,
        )
        # The noisy accessor is seeded by the rows each fit drew, so
        # another seed, which draws other rows, gives other values.
        r_a.bootstrap(show_progress=False)
        r_b.bootstrap(show_progress=False)
        assert r_a.n_resamples == r_b.n_resamples == 10
        assert r_a.parameters != r_b.parameters

    def test_generator_passthrough_advances_caller_state(self, tiny_dfd: DataFrameDict) -> None:
        # When the caller passes a Generator, the Resampler uses *that*
        # generator -- so subsequent draws by the caller see the
        # advance. This is the "you own the state" half of the ENG-08
        # contract.
        g = np.random.default_rng(7)
        before = g.random()
        r = Resampler(
            estimator=_StubEstimator(),
            x=tiny_dfd,
            accessor=_accessor,
            use_jackknife=False,
            bootstrap_rounds=2,
            random_state=g,
        )
        r.bootstrap(show_progress=False)
        after = g.random()
        # The Resampler must have consumed some entropy in between.
        # We can't predict ``after`` without modeling the consumption,
        # but we can assert that ``before`` and ``after`` are different
        # (vanishingly unlikely otherwise).
        assert before != after

    @pytest.mark.parametrize(
        "settings", [{"bootstrap_rounds": 3}, {"fraction_excluded": 0.5}], ids=["bootstrap", "fractional"]
    )
    def test_the_seed_picks_the_rows(self, tiny_dfd: DataFrameDict, settings: dict) -> None:
        """The same seed draws the same rows for every fit; another seed draws other rows."""

        def rows(seed: int) -> list[list[int]]:
            r = Resampler(
                estimator=_RowsEstimator(),
                x=tiny_dfd,
                accessor=_rows,
                use_jackknife=False,
                random_state=seed,
                **settings,
            )
            return r.resample(show_progress=False).parameters

        assert rows(42) == rows(42)
        assert rows(42) != rows(43)

    def test_fractional_reproducible(self, tiny_dfd: DataFrameDict) -> None:
        r_a = Resampler(
            estimator=_StubEstimator(),
            x=tiny_dfd,
            accessor=_accessor,
            use_jackknife=False,
            fraction_excluded=0.5,
            random_state=123,
        )
        r_b = Resampler(
            estimator=_StubEstimator(),
            x=tiny_dfd,
            accessor=_accessor,
            use_jackknife=False,
            fraction_excluded=0.5,
            random_state=123,
        )
        r_a.fractional(show_progress=False)
        r_b.fractional(show_progress=False)
        # Same seed -> same shuffle sequence -> same train-sample
        # sizes per iteration.
        assert _train_size_index(r_a.parameters) == _train_size_index(r_b.parameters)


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------


class _Regression(BaseEstimator):
    """Least squares of y1 on f1, and the mean of f1."""

    def __init__(self, dummy: int = 1) -> None:
        self.dummy = dummy

    def fit(self, X: DataFrameDict, y: object | None = None) -> _Regression:  # noqa: ARG002
        x, response = X["F"]["main"]["f1"].to_numpy(), X["Y"]["out"]["y1"].to_numpy()
        self.mean_ = float(x.mean())
        self.slope_ = float((x - x.mean()) @ response / ((x - x.mean()) @ x))
        return self


def _mean_and_slope(model: _Regression) -> dict[str, float]:
    return {"mean": model.mean_, "slope": model.slope_}


def _xy(rows: int) -> tuple[np.ndarray, np.ndarray, DataFrameDict]:
    """Return x, y and the container of both, for a straight line with noise."""
    rng = np.random.default_rng(11)
    x = rng.standard_normal(rows)
    y = 2.0 * x + rng.standard_normal(rows)
    blocks = {"F": {"main": pd.DataFrame({"f1": x})}, "Y": {"out": pd.DataFrame({"y1": y})}}
    return x, y, DataFrameDict(blocks)


class TestSummary:
    def test_the_jackknife_standard_errors_in_closed_form(self) -> None:
        """For a mean it is ``s / sqrt(N)``; for a slope it follows from the residuals and leverages.

        Leaving out row i moves a least-squares slope by ``(x_i - xbar) e_i / (Sxx (1 - h_i))``.
        """
        x, y, blocks = _xy(25)
        r = Resampler(_Regression(), blocks, _mean_and_slope).resample(show_progress=False)
        table = r.summary()

        centered = x - x.mean()
        sxx = centered @ centered
        slope = centered @ y / sxx
        residual = y - y.mean() - slope * centered
        moved = centered * residual / (sxx * (1 - 1 / 25 - centered**2 / sxx))
        slope_error = np.sqrt(24 / 25 * np.sum((moved - moved.mean()) ** 2))

        assert list(table.columns) == ["estimate", "standard_error"]
        assert list(table.index) == ["mean", "slope"]
        np.testing.assert_allclose(table["estimate"], [x.mean(), slope], rtol=1e-9)
        np.testing.assert_allclose(table["standard_error"], [x.std(ddof=1) / 5, slope_error], rtol=1e-9)

    def test_the_bootstrap_standard_error_is_the_spread_of_the_estimates(self) -> None:
        x, _, blocks = _xy(25)
        r = Resampler(_Regression(), blocks, _mean_and_slope, use_jackknife=False, bootstrap_rounds=40, random_state=0)
        table = r.resample(show_progress=False).summary()
        means = [p["mean"] for p in r.parameters]
        assert len(means) == 40
        assert table.loc["mean", "standard_error"] == pytest.approx(np.std(means, ddof=1), rel=1e-9)
        assert table.loc["mean", "estimate"] == pytest.approx(x.mean(), rel=1e-9)  # of all rows, not the mean of draws

    def test_one_bootstrap_round_has_no_standard_error(self) -> None:
        _, _, blocks = _xy(25)
        r = Resampler(_Regression(), blocks, _mean_and_slope, use_jackknife=False, bootstrap_rounds=1, random_state=0)
        table = r.resample(show_progress=False).summary()
        assert table["standard_error"].isna().all()
        assert table["estimate"].notna().all()

    @pytest.mark.parametrize(("fraction", "left_out"), [(0.1, 30), (0.5, 150), (0.8, 240)])
    def test_the_fractional_standard_error_does_not_follow_the_fraction(self, fraction: float, left_out: int) -> None:
        """The delete-d jackknife of a mean is ``s / sqrt(N)`` for every d, here estimated from 300 subsets.

        The standard deviation of 300 draws is known to 1 / sqrt(600) = 4% (one standard deviation).
        """
        x, _, blocks = _xy(300)
        r = Resampler(
            _Regression(), blocks, _mean_and_slope, use_jackknife=False, fraction_excluded=fraction, random_state=1
        )
        got = r.resample(show_progress=False).summary().loc["mean", "standard_error"]
        spread = np.std([p["mean"] for p in r.parameters], ddof=1)
        assert got == pytest.approx(np.sqrt((300 - left_out) / left_out) * spread, rel=1e-9)
        assert got == pytest.approx(x.std(ddof=1) / np.sqrt(300), rel=0.16)

    def test_parameters_without_names_are_numbered(self) -> None:
        """An accessor that returns an array, or one number, gives rows labeled by position."""
        x, _, blocks = _xy(12)
        error = x.std(ddof=1) / np.sqrt(12)
        for accessor in (lambda m: np.array([m.mean_, -m.mean_]), lambda m: m.mean_):
            table = Resampler(_Regression(), blocks, accessor).resample(show_progress=False).summary()
            assert list(table.index) == list(range(len(table)))
            np.testing.assert_allclose(table["standard_error"], error, rtol=1e-9)

    def test_nothing_resampled_has_no_summary(self, tiny_dfd: DataFrameDict) -> None:
        r = Resampler(_StubEstimator(), tiny_dfd, _accessor)
        with pytest.raises(ValueError, match=r"^Nothing was resampled yet: call resample\(\) before summary\(\)\.$"):
            r.summary()


# ---------------------------------------------------------------------------
# plot_results
# ---------------------------------------------------------------------------


class TestPlotResults:
    def test_plot_results_returns_figure(self, tiny_dfd: DataFrameDict) -> None:
        import plotly.graph_objects as go

        r = Resampler(
            estimator=_RowsEstimator(),
            x=tiny_dfd,
            accessor=_noisy_accessor,
            use_jackknife=False,
            bootstrap_rounds=8,
            random_state=0,
        )
        r.bootstrap(show_progress=False)
        fig = r.plot_results()
        assert isinstance(fig, go.Figure)

    def test_plot_results_with_cutoff_adds_vline(self, tiny_dfd: DataFrameDict) -> None:
        r = Resampler(
            estimator=_RowsEstimator(),
            x=tiny_dfd,
            accessor=_noisy_accessor,
            use_jackknife=False,
            bootstrap_rounds=8,
            random_state=0,
        )
        r.bootstrap(show_progress=False)
        fig = r.plot_results(cutoff=0.5)
        assert fig.layout.xaxis.title.text == "Parameter Value (bootstrap estimates)"
        # The added vertical line should appear in the figure layout shapes.
        shapes = fig.layout.shapes
        assert len(shapes) >= 1

    def test_the_axis_of_a_fractional_resampling_says_how_many_rows_were_left_out(
        self, tiny_dfd: DataFrameDict
    ) -> None:
        r = Resampler(
            _RowsEstimator(), tiny_dfd, _noisy_accessor, use_jackknife=False, fraction_excluded=0.3, random_state=0
        )
        fig = r.resample(show_progress=False).plot_results()
        assert (
            fig.layout.xaxis.title.text
            == "Parameter Value (estimates with 3 of 10 rows left out; their spread is not the standard error)"
        )

    @staticmethod
    def _jackknife_of_row_means(accessor: Callable[[_RowsEstimator], object]) -> Resampler:
        """Leaving out row i of the rows 0 to 9 leaves a mean row label of (45 - i) / 9, from 4 to 5."""
        x = DataFrameDict({"F": {"main": pd.DataFrame(np.zeros((10, 1)), columns=["f1"])}})
        return Resampler(estimator=_RowsEstimator(), x=x, accessor=accessor).resample(show_progress=False)

    def test_each_density_spans_every_resampled_value(self) -> None:
        """Two parameters, from -5 to -4 and from 4 to 5: a fixed grid from 0 to 2 drew neither."""
        r = self._jackknife_of_row_means(lambda m: {"low": -float(np.mean(m.rows_)), "high": float(np.mean(m.rows_))})
        fig = r.plot_results()
        named = [trace for trace in fig.data if trace.name is not None]

        # Ordered by median, largest first: "high" (4.5) above "low" (-4.5).
        assert [trace.name for trace in named] == ["high", "low"]
        for trace in named:
            np.testing.assert_array_equal(trace.x, np.linspace(-5.0, 5.0, 500))

        # Batlow, the package's color map, runs from #faccfa to #011959: the first row takes its dark end, the
        # last its light end, at opacity 0.6.
        assert [trace.fillcolor for trace in named] == ["rgba(1, 25, 89, 0.6)", "rgba(250, 204, 250, 0.6)"]

        # norm="probability": each density sums to 1 over the grid. The first row sits at 0, and the
        # second one spacing below it, 0.1 times the tallest density.
        first_base, second_base = fig.layout.yaxis.tickvals
        top = np.asarray(named[0].y) - first_base
        bottom = np.asarray(named[1].y) - second_base
        assert first_base == 0.0
        assert top.sum() == pytest.approx(1.0, rel=1e-12)
        assert bottom.sum() == pytest.approx(1.0, rel=1e-12)
        assert second_base == pytest.approx(-0.1 * max(top.max(), bottom.max()), rel=1e-12)

        layout = fig.layout
        assert layout.title.text == "Resampling Results"
        assert layout.font.size == 16
        assert layout.plot_bgcolor == "white"
        assert (
            layout.xaxis.title.text
            == "Parameter Value (leave-one-out estimates; their spread is not the standard error)"
        )
        assert layout.yaxis.title.text == "Parameter Index"
        for axis in (layout.xaxis, layout.yaxis):
            assert (axis.showgrid, axis.zeroline, axis.showticklabels) == (True, False, True)
        assert layout.shapes == ()
        assert layout.annotations == ()

    def test_a_cutoff_is_a_dashed_red_line_labelled_at_its_top_left(self) -> None:
        r = self._jackknife_of_row_means(lambda m: {"low": -float(np.mean(m.rows_)), "high": float(np.mean(m.rows_))})
        fig = r.plot_results(cutoff=1.0)
        (line,) = fig.layout.shapes
        assert (line.x0, line.x1, line.line.color, line.line.dash) == (1.0, 1.0, "red", "dash")
        (label,) = fig.layout.annotations
        # The label ends at the line (anchored on its right), at the top of the plot.
        assert (label.text, label.x, label.xanchor, label.y, label.yanchor) == ("Cutoff", 1.0, "right", 1, "top")

    def test_an_array_valued_accessor_is_labelled_by_position(self) -> None:
        """An accessor returning an array gives integer column labels, which ridgeplot could not join."""
        r = self._jackknife_of_row_means(lambda m: np.array([-np.mean(m.rows_), np.mean(m.rows_)]))
        fig = r.plot_results()
        assert [trace.name for trace in fig.data if trace.name is not None] == ["1", "0"]
