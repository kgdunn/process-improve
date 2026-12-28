import importlib
import pathlib
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.monitoring import control_charts
from process_improve.monitoring.control_charts import (
    ControlChart,
    _tau_from_training_errors,
    _training_error_radicand,
)
from process_improve.monitoring.metrics import calculate_cpk
from process_improve.monitoring.tools import (
    get_monitoring_tool_specs,
)
from process_improve.tool_safety import ToolInputInvalidError
from process_improve.tool_spec import execute_tool_call


class TestIndividualsChartBesideTheReferenceInR:
    """The individuals chart takes another sigma than the reference R package does.

    On the 100 values of https://openmv.net/file/rubber-colour.csv the reference R package, asked for a chart of
    type "xbar.one", prints center 238.78 and std.dev 10.43234. The centers agree. The package's sigma is the sample
    standard deviation of all the values; the reference's is the average moving range divided by 1.128, d2 of two
    values. The limits at three sigma are therefore not the same:

    ===================  ========  ======  ======
    Sigma from           Sigma     Lower   Upper
    ===================  ========  ======  ======
    all values (ours)    10.84471  206.25  271.31
    moving range (R)     10.43234  207.48  270.08
    ===================  ========  ======  ======
    """

    folder = pathlib.Path(__file__).parents[1] / "src" / "process_improve" / "datasets" / "monitoring"
    cc_values = pd.read_csv(folder / "rubber-colour.csv")
    y = cc_values["Colour"]

    # A test method, not the class body, so that the tests that reach the chart are known to mutmut.
    def test_the_regular_chart_takes_the_standard_deviation_of_all_values(self) -> None:
        y = self.y.to_numpy()
        cc_regular = ControlChart(variant="xbar.no.subgroup", style="regular")
        cc_regular.calculate_limits(self.y)
        assert cc_regular.target == pytest.approx(238.78, abs=1e-9)  # also what the reference prints
        assert cc_regular.s == pytest.approx(y.std(ddof=1), rel=1e-12)
        assert cc_regular.s == pytest.approx(10.84471, abs=5e-6)

        # What the reference R package takes instead, reproduced to the digits it prints.
        from_moving_range = np.abs(np.diff(y)).mean() / 1.128
        assert from_moving_range == pytest.approx(10.43234, abs=5e-6)
        limits = [y.mean() + side * 3 * sigma for sigma in (cc_regular.s, from_moving_range) for side in (-1, 1)]
        assert limits == pytest.approx([206.25, 271.31, 207.48, 270.08], abs=5e-3)

    def test_the_robust_chart_takes_the_median_and_the_scaled_mad(self) -> None:
        y = self.y.to_numpy()
        cc_robust = ControlChart(variant="xbar.no.subgroup", style="robust")
        cc_robust.calculate_limits(self.y)
        assert cc_robust.target == pytest.approx(np.median(y), rel=1e-12)
        assert cc_robust.s == pytest.approx(1.4826 * np.median(np.abs(y - np.median(y))), rel=1e-12)


class TestControlChart:
    """Generic control chart tests."""

    y = np.array([33, 30, 29, 30, 27, 32, 17])
    # Simulated in R: loc=50, sd=4
    known_s = np.array([41.5, 43.0, 51.8, 50.4, 45.6, 49.5, 45.3, 49.0, 41.4, 51.8, 58.4])

    def test_robust_xbar_flags_the_outlier(self) -> None:
        cc_robust = ControlChart(
            variant="xbar.no.subgroup",
            style="robust",
        )
        cc_robust.calculate_limits(self.y)
        assert cc_robust.target == np.median(self.y[0:-1])
        assert np.all(self.y[cc_robust.idx_outside_3S] == [17])

    def test_with_known_s(self) -> None:
        cc_hw = ControlChart(variant="hw")
        cc_hw.calculate_limits(self.known_s, target=50, sigma=4)
        assert cc_hw.target == 50
        assert cc_hw.s == 4


class TestHoltWintersControlChart:
    """Testing the Holt-Winters control chart settings."""

    y = np.array([10.09, 9.08, 3.14, 7.00, 11.47, 11.95, 3.96, 8.18, 1.87, 8.72])

    medium_length = np.array(
        [
            98.235,
            93.380,
            98.345,
            92.535,
            93.635,
            92.595,
            98.715,
            98.715,
            103.365,
            93.945,
            91.185,
        ]
    )

    short_length = np.array([86.115, 91.615])
    with_missing = np.array(
        [
            101.613,
            94.355,
            100.806,
            100.269,
            100.269,
            102.419,
            106.452,
            102.688,
            111.828,
            100.538,
            147.043,
            104.301,
            101.613,
            98.118,
            95.161,
            np.nan,
            95.968,
            96.505,
            101.075,
            96.505,
            99.731,
            94.892,
            98.118,
            100.000,
            99.462,
        ]
    )

    @pytest.mark.parametrize(
        ("pinned", "message"),
        [
            ({"ld_1": 1.2, "ld_2": 0.5}, r"^Lambda_1 must be less than or equal to 1\.0\.$"),
            ({"ld_1": -1, "ld_2": 0.5}, r"^Lambda_1 must be greater than or equal to zero\.$"),
            ({"ld_1": 0.5, "ld_2": 1.2}, r"^Lambda_2 must be less than or equal to 1\.0\.$"),
            ({"ld_1": 0.5, "ld_2": -1}, r"^Lambda_2 must be greater than or equal to zero\.$"),
            # A weight pinned on its own is checked as well.
            ({"ld_2": 5.0}, r"^Lambda_2 must be less than or equal to 1\.0\.$"),
            ({"ld_1": -0.5}, r"^Lambda_1 must be greater than or equal to zero\.$"),
        ],
    )
    def test_asserts(self, pinned: dict, message: str) -> None:
        """Checks that the required asserts are raised."""
        cc_assert = ControlChart()
        with pytest.raises(ValueError, match=message):
            cc_assert.calculate_limits(self.y, **pinned)

    def test_hw_chart_missing_values(self) -> None:
        """The target is the median of the values present; ``s`` is a regression pin from this package."""
        cc_missing = ControlChart()
        cc_missing.calculate_limits(self.with_missing, ld_1=0.4, ld_2=0.7)
        assert cc_missing.target == pytest.approx(np.nanmedian(self.with_missing), rel=1e-12)
        # `s` is the robust scale of the one-step-ahead prediction errors. The
        # earlier pin of ~6.5 was measured with a biweight rho whose consistency
        # constant was conflated with the cutoff k = 2.52, shrinking every scale
        # estimate by sqrt(2.52 * 0.30612) = 0.878; the corrected value is the
        # same estimate divided by that factor. It was 7.45 until 2.9.0, when the
        # missing row 15 was given an error above its forecast, which happened to
        # hold up a level that was falling after the 147.043 of row 10; the forecast
        # now carries on down, and rows 16 to 18 lie further from it.
        assert cc_missing.s == pytest.approx(8.957, abs=1e-3)

    def test_hw_short_length(self) -> None:
        """Ensures that short length sequences are also handled well."""
        cc_short = ControlChart()
        cc_short.calculate_limits(self.short_length, ld_1=0.2, ld_2=0.5)
        assert cc_short.target == pytest.approx((86.115 + 91.615) / 2.0, abs=1e-3)
        assert cc_short.s == pytest.approx(np.std([86.115, 91.615], ddof=1))

    def test_hw_medium_length(self) -> None:
        """The target is the median of a sequence of 11; ``s`` is a regression pin from this package."""
        cc_medium = ControlChart()
        cc_medium.calculate_limits(self.medium_length, ld_1=0.2, ld_2=0.5)
        assert cc_medium.target == pytest.approx(np.median(self.medium_length), rel=1e-12)
        # 5.116 = the pre-fix pin of 4.493 divided by the removed 0.878 biweight
        # consistency bias (see the note on cc_missing.s above).
        assert cc_medium.s == pytest.approx(5.116, abs=1e-3)
        assert len(cc_medium.idx_outside_3S) == 0


def test_hw_constant_warmup_raises_value_error() -> None:
    """A constant warm-up window must raise instead of giving NaN limits (SEC-22).

    With sigma_0 = MAD = 0 the control limits would silently collapse to 0/NaN.
    """
    cc = ControlChart()
    constant = np.full(12, 42.0)
    with pytest.raises(ValueError, match=r"zero.*variance"):
        cc.calculate_limits(constant, ld_1=0.4, ld_2=0.7)


def test_calculate_limits_rejects_unknown_kwargs() -> None:
    """Only the Holt-Winters lambdas may be pinned via ``**kwargs``.

    A blanket ``setattr`` previously let any kwarg silently overwrite internal
    state (``s``, ``target``, ``train_samples``, even a method) and swallowed
    typos. Unknown kwargs must now raise a clear ``ValueError`` and must not
    mutate the instance.
    """
    rng = np.random.default_rng(0)
    y = 50.0 + rng.standard_normal(40)

    cc = ControlChart()
    with pytest.raises(ValueError, match="unexpected keyword argument"):
        cc.calculate_limits(y, ld_1=0.4, ld_2=0.7, train_samples=[0, 1])

    # A typo of a real attribute is rejected rather than silently shadowing it.
    cc2 = ControlChart()
    with pytest.raises(ValueError, match="unexpected keyword argument"):
        cc2.calculate_limits(y, target_value=999)

    # The legitimate lambdas still flow through and fit succeeds.
    cc3 = ControlChart()
    cc3.calculate_limits(y, ld_1=0.4, ld_2=0.7)
    assert cc3.ld_1 == pytest.approx(0.4)
    assert cc3.ld_2 == pytest.approx(0.7)


@pytest.mark.parametrize("sigma", [-1.0, 0.0, 1e300])
def test_calculate_limits_rejects_a_non_positive_sigma(sigma: float) -> None:
    """A zero or negative standard deviation is rejected up front, and so is one of 1e300 or more."""
    rng = np.random.default_rng(1)
    y = 50.0 + rng.standard_normal(40)
    cc = ControlChart()
    message = re.escape(
        f"The given standard deviation must be positive and not excessively large (0 < sigma < 1e300); got {sigma}."
    )
    with pytest.raises(ValueError, match=message):
        cc.calculate_limits(y, sigma=sigma)


def test_unsupported_variant_cannot_estimate_limits() -> None:
    """A variant with no fitting routine (e.g. a moving-range chart) is rejected at construction.

    Previously it slipped through every fit branch and surfaced much later as
    a misleading "input is likely constant or too short" error.
    """
    with pytest.raises(ValueError, match="not implemented"):
        ControlChart(variant="moving.range")


def test_unknown_style_for_xbar_no_subgroup_raises() -> None:
    """An unrecognized style leaves the xbar fit incomplete, which raises."""
    rng = np.random.default_rng(3)
    y = 50.0 + rng.standard_normal(40)
    cc = ControlChart(style="banana", variant="xbar.no.subgroup")
    message = (
        r"^Control chart limits could not be estimated; the input is likely "
        r"constant or too short to fit the chosen variant\.$"
    )
    with pytest.raises(ValueError, match=message):
        cc.calculate_limits(y)


@pytest.mark.parametrize("variant", ["xbar.no.subgroup", "ewma", "cusum"])
@pytest.mark.parametrize("given", [{"target": 50.0}, {"sigma": 1.0}])
def test_unknown_style_with_one_of_target_and_sigma_given_raises(variant: str, given: dict) -> None:
    """Either one given is not enough: the style estimates neither, so the other stays missing."""
    y = 50.0 + np.random.default_rng(3).standard_normal(40)
    with pytest.raises(ValueError, match="could not be estimated"):
        ControlChart(style="banana", variant=variant).calculate_limits(y, **given)


@pytest.mark.parametrize("style", ["robust", "regular"])
def test_xbar_no_subgroup_keeps_a_given_target_and_s(style: str) -> None:
    """A given target and s are used as they are, and only a missing one is estimated.

    Both used to be replaced by estimates from the data, so a chart could not be drawn
    from known (Phase I) values, and a shift that had moved the data's own center was
    judged against that moved center.
    """
    rng = np.random.default_rng(1)
    y = np.concatenate([rng.normal(50, 2, 60), rng.normal(54, 2, 20)])  # a two-sigma shift at 60

    def fit(**given: float) -> ControlChart:
        chart = ControlChart(variant="xbar.no.subgroup", style=style)
        chart.calculate_limits(y, **given)
        return chart

    known, estimated = fit(target=50.0, sigma=2.0), fit()
    assert (known.target, known.s) == (50.0, 2.0)
    assert known.idx_outside_3S == np.nonzero(np.abs(y - 50.0) > 6.0)[0].tolist()
    assert len(known.idx_outside_3S) > len(estimated.idx_outside_3S)

    only_target, only_s = fit(target=50.0), fit(sigma=2.0)
    assert (only_target.target, only_target.s) == (50.0, estimated.s)
    assert (only_s.target, only_s.s) == (estimated.target, 2.0)


def test_hw_zero_mad_but_nonconstant_warmup_falls_back_to_std() -> None:
    """Symmetric warm-up residuals give MAD = 0 without being constant.

    sigma_0 must then fall back to the regular standard deviation instead of
    raising the constant-warm-up ValueError or poisoning the limits with 0.
    """
    rng = np.random.default_rng(4)
    warm_up = [5.0] * 8 + [1.0, 9.0]  # median 5, residuals symmetric: MAD = 0
    tail = (5.0 + rng.standard_normal(20)).tolist()
    y = np.array(warm_up + tail)

    cc = ControlChart()
    cc.calculate_limits(y, target=5.0, ld_1=0.5, ld_2=0.8)

    residuals = np.array(warm_up) - 5.0
    expected_std = float(pd.Series(residuals).std())
    assert cc.warm_up["sigma_0"] == pytest.approx(expected_std)
    assert cc.s is not None
    assert np.isfinite(cc.s)


def test_rho_boundary_values() -> None:
    """Bi-weight rho: zero at 0, capped at c_k beyond |x| > k, continuous at k.

    The cap is the consistency constant c_k = 3.266736 (E[rho(Z)] = 1 for
    standard-normal Z), not the cutoff k = 2.52; the two were previously
    conflated, shrinking every scale estimate built from rho by 12 percent.
    """
    from process_improve.monitoring.control_charts import BIWEIGHT_RHO_CONSISTENCY, rho

    assert rho(0.0) == pytest.approx(0.0)
    assert rho(5.0) == pytest.approx(BIWEIGHT_RHO_CONSISTENCY)
    assert rho(-5.0) == pytest.approx(BIWEIGHT_RHO_CONSISTENCY)
    assert rho(2.52) == pytest.approx(BIWEIGHT_RHO_CONSISTENCY)


def test_psi_boundary_values() -> None:
    """Huber psi: identity inside |x| < k, clipped to k * sign(x) outside."""
    from process_improve.monitoring.control_charts import psi

    assert psi(1.5) == pytest.approx(1.5)
    assert psi(3.0) == pytest.approx(2.0)
    assert psi(-3.0) == pytest.approx(-2.0)
    assert psi(2.0) == pytest.approx(2.0)


def test_psi_with_a_zero_threshold_is_zero() -> None:
    """With k = 0 every value is clipped to k * sign(x) = 0, the value 0 itself included."""
    from process_improve.monitoring.control_charts import psi

    assert [psi(x, k=0.0) for x in (-1.5, 0.0, 2.0)] == [0.0, 0.0, 0.0]


def test_rho_array_reads_none_as_missing() -> None:
    """An object array is read as floats: None is NaN, and the result is float64.

    rho(1) = c_k (1 - (1 - (1 / 2.52)^2)^3) = 3.266736 x 0.401925 = 1.312983, by hand.
    """
    from process_improve.monitoring.control_charts import BIWEIGHT_RHO_CONSISTENCY, _rho_array

    actual = _rho_array(np.array([0.0, None, 1.0, 3.0], dtype=object))
    assert actual.dtype == np.float64
    expected = [0.0, np.nan, BIWEIGHT_RHO_CONSISTENCY * (1 - (1 - (1 / 2.52) ** 2) ** 3), BIWEIGHT_RHO_CONSISTENCY]
    np.testing.assert_allclose(actual, expected, equal_nan=True)
    assert actual[2] == pytest.approx(1.312983, abs=1e-6)


def test_rho_array_matches_scalar_rho() -> None:
    """``_rho_array`` is the scalar ``rho`` applied element-wise, as ``np.vectorize(rho)`` was.

    It scores every cell of the Holt-Winters lambda grid, so a drift from the scalar function
    could move the chosen lambdas. Covers the cutoff and its neighboring floats, signed zero,
    both saturated tails, infinities and NaN, plus a dense sweep of the polynomial branch. A
    huge |x| must not overflow (and warn) inside the branch that ``np.where`` discards.
    """
    from process_improve.monitoring.control_charts import _rho_array, rho

    k = 2.52
    edges = [0.0, -0.0, k, -k, np.nextafter(k, 0.0), np.nextafter(k, 9.0), 1e200, -1e200, np.inf, -np.inf, np.nan]
    x = np.concatenate([edges, np.random.default_rng(0).uniform(-4.0, 4.0, 10_000)])
    expected = np.array([rho(v) for v in x], dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        actual = _rho_array(x)
    # rho lies in [0, c_k ~ 3.27]; an absolute 1e-15 allows a last-bit libm difference between
    # the scalar and array power loops on other platforms. On Linux x86_64 they are identical.
    np.testing.assert_allclose(actual, expected, rtol=1e-15, atol=1e-15, equal_nan=True)


def test_hw_series_shorter_than_warm_up_has_float_columns() -> None:
    """With N < warm_up_M every fitted column is float64; ``beta_hat`` used to be int64."""
    cc = ControlChart()
    cc.calculate_limits(np.array([10.09, 9.08, 3.14, 7.00, 11.47]))
    assert cc.warm_up_M > cc.N
    assert (cc.df.dtypes == np.float64).all(), cc.df.dtypes.to_dict()
    assert (cc.df["beta_hat"] == 0.0).all()


def test_hw_series_shorter_than_warm_up_takes_its_median_and_standard_deviation() -> None:
    """1, 1.5 and 2 have median 1.5 and standard deviation 0.5: a spread below 1 is a spread."""
    cc = ControlChart()
    cc.calculate_limits([1.0, 1.5, 2.0])
    assert (cc.target, cc.s) == pytest.approx((1.5, 0.5))


@pytest.mark.parametrize(("n", "warm_up"), [(30, 10), (150, 15), (250, 20)])
def test_the_warm_up_is_a_tenth_of_the_series_between_10_and_20_samples(n: int, warm_up: int) -> None:
    """min(20, max(10, ceil(N / 10))), as calculate_limits documents; the rest is the training period."""
    cc = ControlChart(variant="xbar.no.subgroup")
    cc.calculate_limits(np.random.default_rng(n).standard_normal(n))
    assert cc.warm_up_M == cc.warm_up["M"] == warm_up
    assert cc.train_samples == list(range(warm_up, n))


def test_a_column_vector_is_charted_as_its_values() -> None:
    """An (N, 1) array is flattened: the regular chart's target and s are its mean and standard deviation."""
    y = np.array([[1.0], [2.0], [4.0], [7.0]])
    cc = ControlChart(variant="xbar.no.subgroup", style="regular")
    cc.calculate_limits(y)
    assert (cc.target, cc.s) == pytest.approx((3.5, np.sqrt(7.0)))  # deviations -2.5, -1.5, 0.5, 3.5


@pytest.mark.parametrize("variant", ["xbar.no.subgroup", "ewma"])
def test_a_point_on_a_limit_is_not_outside_it(variant: str) -> None:
    """With target 0 and s 1 the limits are exactly -3 and 3 (an EWMA weight of 1 charts each value)."""
    cc = ControlChart(variant=variant)
    weight = {"ld_1": 1.0} if variant == "ewma" else {}
    cc.calculate_limits(np.array([3.0, -3.0, 3.5, 0.0, -3.5]), target=0.0, sigma=1.0, **weight)
    assert cc.idx_outside_3S == [2, 4]


def _assert_same(actual, expected, name: str) -> None:
    """Equality for chart attributes: frames, series, arrays, dicts and NaN-aware scalars."""
    if isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(actual, expected, obj=name)
    elif isinstance(expected, pd.Series):
        pd.testing.assert_series_equal(actual, expected, obj=name)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys(), name
        for key, value in expected.items():
            _assert_same(actual[key], value, f"{name}[{key!r}]")
    elif isinstance(expected, (np.ndarray, list)):
        np.testing.assert_array_equal(actual, expected, err_msg=name)
    else:
        assert type(actual) is type(expected), name
        assert (pd.isna(actual) and pd.isna(expected)) or actual == expected, (name, actual, expected)


_SERIES_A = 50.0 + 2.0 * np.random.default_rng(1).standard_normal(120)
_SERIES_B = 80.0 + 5.0 * np.random.default_rng(2).standard_normal(60)


@pytest.mark.parametrize(
    ("variant", "first", "first_kwargs", "second_kwargs"),
    [
        pytest.param("hw", _SERIES_A, {}, {}, id="new-level-and-length"),
        pytest.param(
            "hw", _SERIES_A, {"target": 50.0, "sigma": 2.0, "ld_1": 0.4, "ld_2": 0.7}, {}, id="pinned-then-free"
        ),
        pytest.param("hw", _SERIES_A, {}, {"target": 80.0, "sigma": 5.0}, id="free-then-pinned"),
        pytest.param("hw", np.full(30, 42.0), {}, {}, id="failed-fit-first"),
        pytest.param("hw", _SERIES_A[:5], {}, {}, id="short-series-first"),
        pytest.param("xbar.no.subgroup", _SERIES_A, {}, {}, id="xbar"),
    ],
)
def test_reused_chart_matches_a_fresh_one(
    variant: str, first: np.ndarray, first_kwargs: dict, second_kwargs: dict
) -> None:
    """A chart reused for a second series ends in exactly the state of a fresh chart.

    It used to keep the first series' target and s as if they had been given (a mean-80
    series got the mean-50 series' target), reuse its fitted lambdas instead of searching
    again, and raise on a second series of a different length.
    """
    fresh = ControlChart(variant=variant)
    fresh.calculate_limits(_SERIES_B, **second_kwargs)

    reused = ControlChart(variant=variant)
    if np.ptp(first) == 0:
        with pytest.raises(ValueError, match="zero"):
            reused.calculate_limits(first, **first_kwargs)
    else:
        reused.calculate_limits(first, **first_kwargs)
    reused.calculate_limits(_SERIES_B, **second_kwargs)

    assert vars(reused).keys() == vars(fresh).keys()
    for name, value in vars(fresh).items():
        _assert_same(getattr(reused, name), value, name)


def test_cpk_well_centered_process() -> None:
    """Cpk for a well-centered process with wide specs should be high."""
    rng = np.random.default_rng(42)
    data = pd.DataFrame({"value": rng.normal(loc=50, scale=2, size=500)})
    result = calculate_cpk(data, "value", specifications=(40, 60), trim_percentile=0)
    assert result.cpk > 1.0, f"Expected Cpk > 1.0 for well-centered process, got {result.cpk}"


def test_cpk_classical_vs_robust() -> None:
    """Both classical and robust Cpk should be positive for normal data."""
    rng = np.random.default_rng(42)
    data = pd.DataFrame({"value": rng.normal(loc=50, scale=2, size=500)})
    cpk_classical = calculate_cpk(data, "value", specifications=(40, 60), trim_percentile=0)
    cpk_robust = calculate_cpk(data, "value", specifications=(40, 60), trim_percentile=2.5)
    assert cpk_classical.cpk > 0
    assert cpk_robust.cpk > 0


def test_cpk_shifted_process() -> None:
    """Process shifted toward upper spec should have lower Cpk, limited by upper side."""
    rng = np.random.default_rng(42)
    data = pd.DataFrame({"value": rng.normal(loc=58, scale=2, size=500)})
    result = calculate_cpk(data, "value", specifications=(40, 60), trim_percentile=0)
    expected = (60 - data["value"].mean()) / (3 * data["value"].std())
    assert result.cpk == pytest.approx(expected, abs=1e-6)
    assert result.cpk < 1.0, "Shifted process near spec should have Cpk < 1"


def test_cpk_column_name_specs() -> None:
    """Specs given as column names should produce same result as numeric specs."""
    rng = np.random.default_rng(42)
    data = pd.DataFrame({"value": rng.normal(loc=50, scale=2, size=500)})
    data["lower"] = 40.0
    data["upper"] = 60.0
    cpk_numeric = calculate_cpk(data, "value", specifications=(40, 60), trim_percentile=0)
    cpk_col = calculate_cpk(data, "value", specifications=("lower", "upper"), trim_percentile=0)
    assert cpk_col.cpk == pytest.approx(cpk_numeric.cpk, abs=0.01)


def test_cpk_estimates_specs_from_data_when_none() -> None:
    """When a spec is None, it is estimated from the data via trim_percentile."""
    rng = np.random.default_rng(7)
    data = pd.DataFrame({"value": rng.normal(loc=50, scale=2, size=500)})
    result = calculate_cpk(data, "value", specifications=(None, None), trim_percentile=2.5)
    assert np.isfinite(result.cpk)


def test_cpk_returns_rsd() -> None:
    """calculate_cpk reports the RSD of the DATA alongside Cpk.

    Earlier versions divided the spread by the distance-to-spec center, which
    is not an RSD of anything and changed value when the spec limits moved.
    """
    rng = np.random.default_rng(42)
    data = pd.DataFrame({"value": rng.normal(loc=50, scale=2, size=500)})
    result = calculate_cpk(data, "value", specifications=(40, 60), trim_percentile=0)
    assert set(result.keys()) >= {"cpk", "center", "spread", "rsd"}
    assert np.isfinite(result.rsd)
    expected_rsd = float(data["value"].std() / data["value"].mean()) * 100
    assert result.rsd == pytest.approx(expected_rsd, rel=1e-9)


def test_metrics_renamed_attribute_raises_helpful_error() -> None:
    """Accessing the old `calculate_Cpk` name should raise a rename hint."""
    metrics_module = importlib.import_module("process_improve.monitoring.metrics")

    with pytest.raises(AttributeError, match="calculate_cpk"):
        _ = metrics_module.calculate_Cpk

    with pytest.raises(AttributeError, match="no attribute"):
        _ = metrics_module.does_not_exist


# ---------------------------------------------------------------------------
# SEC-24 (#273) -- Cpk on constant column must not return silent inf / NaN
# ---------------------------------------------------------------------------


def test_calculate_cpk_constant_column_emits_warning_and_returns_nan() -> None:
    """A constant column has zero spread; Cpk is undefined. SEC-24 (#273)."""
    data = pd.DataFrame({"value": [50.0] * 20})
    with pytest.warns(RuntimeWarning, match="spread is zero"):
        result = calculate_cpk(data, "value", specifications=(40, 60), trim_percentile=0)
    assert np.isnan(result.cpk)
    # With neither side defined there is no defect rate either, rather than a confident 0 ppm.
    assert np.isnan(result.defects_per_million)
    assert np.isnan(result.defects_per_million_nearer)


def test_calculate_cpk_normal_data_still_returns_finite_value() -> None:
    """Regression: SEC-24 changes must not affect the happy path."""
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"value": rng.normal(50, 1, size=200)})
    result = calculate_cpk(data, "value", specifications=(40, 60), trim_percentile=0)
    assert np.isfinite(result.cpk)
    assert result.cpk > 0


@pytest.mark.parametrize(
    ("trim", "message"),
    [(-1.0, r"must be non-negative; got -1\.0"), (40.0, r"must be < 40 \(typically <= 10-20\); got 40\.0")],
    ids=["negative", "40-or-more"],
)
def test_calculate_cpk_rejects_trim_percentile_out_of_range(trim: float, message: str) -> None:
    """``trim_percentile`` is a percentile in [0, 40); anything else is rejected before computing."""
    data = pd.DataFrame({"value": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match=message):
        calculate_cpk(data, "value", specifications=(0.0, 4.0), trim_percentile=trim)


def test_cpk_near_the_lower_specification_reports_the_lower_side() -> None:
    """41, 42, 43 within 40 to 60: mean 42, standard deviation 1, so 2 sd above the lower limit.

    Cpk is 2 / 3 on the lower side (18 / 3 = 6 on the upper). A normal process 2 sd inside a
    limit puts Phi(-2) = 0.02275 beyond it, 22,750 per million (any normal table).
    """
    result = calculate_cpk(pd.DataFrame({"x": [41.0, 42.0, 43.0]}), "x", specifications=(40, 60), trim_percentile=0)
    assert (result.cpk, result.center, result.spread) == pytest.approx((2 / 3, 2.0, 1.0))
    assert result.rsd == pytest.approx(100 / 42)
    assert result.defects_per_million_nearer == pytest.approx(22_750, abs=1)
    # Tighter than the table, so that a factor of 1.000001 in place of 10^6 shows.
    assert result.defects_per_million_nearer == pytest.approx(stats.norm.cdf(-2.0) * 1e6, rel=1e-9)
    assert result.defects_per_million == pytest.approx((stats.norm.cdf(-2.0) + stats.norm.cdf(-18.0)) * 1e6, rel=1e-9)


@pytest.mark.parametrize("trim", [0, 2.5], ids=["classical", "robust"])
@pytest.mark.parametrize(("specifications", "distance"), [((40, np.nan), 2.0), ((np.nan, 45), 3.0)])
def test_cpk_with_one_specification_is_that_side_s_and_warns_of_nothing(
    specifications: tuple, distance: float, trim: float
) -> None:
    """One limit is ordinary: Cpk is the distance from the centre, 42, to it, over 3 standard deviations.

    The side left out was reported as a constant column. The three values have a standard deviation of 1,
    and Sn = 1.1926 x 1.851 x 1.
    """
    data = pd.DataFrame({"x": [41.0, 42.0, 43.0]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = calculate_cpk(data, "x", specifications=specifications, trim_percentile=trim)
    cpk = distance / 3 / (1.1926 * 1.851 if trim else 1.0)
    assert result.cpk == pytest.approx(cpk)
    assert result.defects_per_million == pytest.approx(stats.norm.cdf(-3 * cpk) * 1e6, rel=1e-9)


def test_cpk_with_one_specification_still_says_that_the_column_has_no_spread() -> None:
    message = (
        r"^Cpk_lower: spread is zero or non-finite; returning NaN\. "
        r"Likely cause: constant column or only one non-NaN value\.$"
    )
    with pytest.warns(RuntimeWarning, match=message) as record:
        result = calculate_cpk(pd.DataFrame({"x": [42.0] * 4}), "x", specifications=(40, np.nan))
    assert len(record) == 1, "nothing is said of the side with no specification"
    assert np.isnan(result.cpk)


def test_cpk_with_no_specification_says_so_and_names_the_caller() -> None:
    message = r"^Neither specification limit was given, so there is no Cpk to work out; returning NaN\.$"
    with pytest.warns(RuntimeWarning, match=message) as record:
        result = calculate_cpk(pd.DataFrame({"x": [41.0, 42.0, 43.0]}), "x")
    assert len(record) == 1
    assert record[0].filename == __file__
    assert np.isnan(result.cpk)


def test_cpk_on_a_tie_reports_the_lower_side() -> None:
    """Specifications given per row: the distances to the lower limit 9 are 1, 2, 3 (mean 2, sd 1).

    Those to the upper limits 12, 15, 18 are 2, 4, 6 (mean 4, sd 2). Both sides have Cpk 2 / 3,
    and the lower side's center and spread are the ones reported.
    """
    data = pd.DataFrame({"x": [10.0, 11.0, 12.0], "lower": 9.0, "upper": [12.0, 15.0, 18.0]})
    result = calculate_cpk(data, "x", specifications=("lower", "upper"), trim_percentile=0)
    assert (result.cpk, result.center, result.spread) == pytest.approx((2 / 3, 2.0, 1.0))


@pytest.mark.parametrize("trim", [0.5, 2.5])
@pytest.mark.parametrize(
    ("specifications", "center"),
    [((-3.0, 30.0), 6.0), ((-30.0, 6.0), 3.0)],
    ids=["lower-side-limits", "upper-side-limits"],
)
def test_cpk_with_trimming_uses_the_median_and_sn(trim: float, specifications: tuple, center: float) -> None:
    """Any trim above zero, even below 1, switches to the median and Sn of each side.

    0, 1, 2, 3, 4, 50, 6 has median 3 and ``robustbase::Sn`` 2.85747; its mean, 9.43, and standard
    deviation, 18.0, would give another answer. The limits 3 below and 30 above leave 6 to the
    lower one; -30 and 6 leave 3 to the upper one.
    """
    data = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0, 50.0, 6.0]})
    result = calculate_cpk(data, "x", specifications=specifications, trim_percentile=trim)
    assert result.center == pytest.approx(center)
    assert result.spread == pytest.approx(2.85747, rel=1e-5)
    assert result.cpk == pytest.approx(center / (3 * 2.85747), rel=1e-5)
    assert result.rsd == pytest.approx(2.85747 / 3 * 100, rel=1e-5)


@pytest.mark.parametrize(
    ("specifications", "side"), [((None, 1000.0), "lower"), ((-1000.0, None), "upper")], ids=["lower", "upper"]
)
def test_cpk_estimates_a_missing_specification_from_the_default_percentiles(specifications: tuple, side: str) -> None:
    """The 2.5th and 97.5th percentiles of 0, 1, ..., 100 are 2.5 and 97.5: each 47.5 from the median 50."""
    result = calculate_cpk(pd.DataFrame({"x": np.arange(101.0)}), "x", specifications=specifications)
    assert result.center == pytest.approx(47.5), side


@pytest.mark.parametrize(("values", "rsd"), [([-1.0, 0.0, 1.0], np.nan), ([0.4, 0.5, 0.6], 20.0)])
def test_cpk_rsd_is_undefined_only_for_data_centred_on_zero(values: list[float], rsd: float) -> None:
    """Standard deviation over mean: 1 / 0 has no value, and 0.1 / 0.5 is 20 percent."""
    result = calculate_cpk(pd.DataFrame({"x": values}), "x", specifications=(-10, 10), trim_percentile=0)
    assert result.rsd == pytest.approx(rsd, nan_ok=True)


class TestHoltWintersControlChartBatchYield:
    """Validate Holt-Winters control chart on batch yield data.

    http://openmv.net/info/batch-yield-and-purity (Kevin Dunn, personal data)
    """

    folder = pathlib.Path(__file__).parents[1] / "src" / "process_improve" / "datasets" / "monitoring"
    cc_values = pd.read_csv(folder / "batch-yield-and-purity.csv")
    subgroups_n = 3
    rounder = int(np.floor(cc_values.shape[0] / 3))
    subgroups = cc_values["yield"].values[0 : (rounder * subgroups_n)].reshape(rounder, 3)
    y = subgroups.mean(axis=1)

    def test_target_and_s(self) -> None:
        cc = ControlChart()
        cc.calculate_limits(self.y)
        assert cc.target == pytest.approx(75.1, abs=1e-1)
        # `s` is the robust one-step-ahead prediction-error scale. The pre-fix pin
        # of 4.16 sat BELOW the process's own robust spread (MAD*1.4826 = 4.20)
        # because the biweight rho conflated the consistency constant with the
        # cutoff k = 2.52; the corrected estimate (with the NaN-aware lambda grid
        # search) lands just above the process spread, as a forecast error should.
        assert cc.s == pytest.approx(4.825, abs=1e-3)


# ---------------------------------------------------------------------------
# Agent-tool wrappers: process_improve.monitoring.tools
# ---------------------------------------------------------------------------


@pytest.fixture
def in_control_series_with_one_outlier() -> list[float]:
    """Mostly tight series with one obvious outlier near the end."""
    rng = np.random.default_rng(7)
    base = list(rng.normal(loc=10.0, scale=0.1, size=30))
    base.append(15.0)  # outlier
    base.extend(rng.normal(loc=10.0, scale=0.1, size=10))
    return [float(v) for v in base]


def test_control_chart_tool_default_holt_winters(in_control_series_with_one_outlier: list[float]) -> None:
    """Default chart_type='holt_winters' returns target, limits, and flags the outlier."""
    result = execute_tool_call("control_chart", {"values": in_control_series_with_one_outlier})

    assert "error" not in result
    assert result["chart_type"] == "holt_winters"
    assert result["style"] == "robust"
    assert result["n_observations"] == len(in_control_series_with_one_outlier)
    assert result["target"] is not None
    assert result["upper_control_limit"] > result["target"]
    assert result["lower_control_limit"] < result["target"]
    # The injected 15.0 should be flagged as out-of-control.
    assert result["n_out_of_control"] >= 1
    assert any(abs(v - 15.0) < 1e-9 for v in result["out_of_control_values"])


@pytest.mark.parametrize("chart_type", ["shewhart", "holt_winters", "ewma", "cusum"])
def test_control_chart_tool_supports_each_chart_type(chart_type: str) -> None:
    """Every chart_type produces a valid result on a generic series."""
    rng = np.random.default_rng(0)
    values = [float(v) for v in rng.normal(loc=0.0, scale=1.0, size=40)]
    result = execute_tool_call("control_chart", {"values": values, "chart_type": chart_type})

    assert "error" not in result
    assert result["chart_type"] == chart_type


def test_control_chart_tool_regular_style() -> None:
    """style='regular' uses mean/std and still returns a coherent result."""
    rng = np.random.default_rng(1)
    values = [float(v) for v in rng.normal(loc=5.0, scale=0.5, size=30)]
    result = execute_tool_call("control_chart", {"values": values, "style": "regular"})

    assert "error" not in result
    assert result["style"] == "regular"
    assert result["target"] == pytest.approx(np.mean(values), rel=0.1)


def test_control_chart_tool_returns_error_on_bad_input() -> None:
    """Non-numeric values are rejected by the pydantic contract."""
    with pytest.raises(ToolInputInvalidError):
        execute_tool_call("control_chart", {"values": ["not", "numbers"]})


def test_process_capability_tool_excellent() -> None:
    """Tight, centered process should report excellent capability (cpk >= 1.67)."""
    rng = np.random.default_rng(2)
    values = [float(v) for v in rng.normal(loc=10.0, scale=0.1, size=200)]
    result = execute_tool_call(
        "process_capability",
        {"values": values, "lower_spec": 9.0, "upper_spec": 11.0, "robust": False},
    )

    assert "error" not in result
    assert result["cpk"] >= 1.67
    assert "Excellent" in result["interpretation"]
    assert result["lower_spec"] == 9.0
    assert result["upper_spec"] == 11.0
    assert result["n"] == len(values)
    assert result["robust"] is False


@pytest.mark.parametrize(
    ("scale", "expected"),
    [
        (0.2, "Good"),  # cpk in [1.33, 1.67)
        (0.3, "Marginal"),  # cpk in [1.0, 1.33)
        (0.6, "Poor"),  # cpk < 1.0
    ],
)
def test_process_capability_tool_interpretation_bands(scale: float, expected: str) -> None:
    """The interpretation string matches the documented capability bands."""
    rng = np.random.default_rng(3)
    values = [float(v) for v in rng.normal(loc=10.0, scale=scale, size=300)]
    result = execute_tool_call(
        "process_capability",
        {"values": values, "lower_spec": 9.0, "upper_spec": 11.0, "robust": False},
    )

    assert "error" not in result
    assert expected in result["interpretation"]


def test_process_capability_tool_one_sided_spec() -> None:
    """Omitting one spec limit is allowed."""
    rng = np.random.default_rng(4)
    values = [float(v) for v in rng.normal(loc=10.0, scale=0.5, size=100)]
    result = execute_tool_call(
        "process_capability",
        {"values": values, "lower_spec": 8.0, "robust": False},
    )

    assert "error" not in result
    assert result["lower_spec"] == 8.0
    assert result["upper_spec"] is None


def test_process_capability_tool_returns_error_on_bad_input() -> None:
    """Non-numeric values are rejected by the pydantic contract."""
    with pytest.raises(ToolInputInvalidError):
        execute_tool_call("process_capability", {"values": ["bad", "input"]})


def test_control_chart_tool_reports_a_constant_series_as_an_error() -> None:
    """A constant series passes the schema but has no spread to chart: the tool reports it, never raises."""
    result = execute_tool_call("control_chart", {"values": [5.0] * 30})
    assert set(result) == {"error"}
    assert "zero (or non-finite) variance" in result["error"]


def test_process_capability_tool_reports_a_failed_calculation_as_an_error(monkeypatch) -> None:
    """An expected failure inside the Cpk calculation comes back as the tool's error envelope."""

    def _fail(*_args, **_kwargs):
        raise ValueError("no usable specification limit")

    monkeypatch.setattr("process_improve.monitoring.metrics.calculate_cpk", _fail)
    result = execute_tool_call("process_capability", {"values": [1.0, 2.0, 3.0, 4.0, 5.0], "lower_spec": 0.0})
    assert result == {"error": "no usable specification limit"}


def test_get_monitoring_tool_specs_lists_both_tools() -> None:
    """The module-level convenience returns both registered specs."""
    specs = get_monitoring_tool_specs()
    names = {spec.get("name") for spec in specs}
    assert {"control_chart", "process_capability"}.issubset(names)


@pytest.mark.parametrize(
    "warm_up",
    [np.full(10, np.nan), np.r_[np.full(9, np.nan), 1.2], np.full(10, 1.2)],
    ids=["all-missing", "one-value", "constant"],
)
def test_hw_warm_up_with_no_spread_raises_even_with_a_given_target(warm_up: np.ndarray) -> None:
    """A warm-up of no values, one value, or one value repeated has no spread to start the scale from.

    For ten readings of 1.2 against the target 0 the residuals are all 1.2: their standard deviation
    is 0, though summing them rounds, and pandas reports 2.3e-16. It must not be taken as a spread.
    """
    y = np.r_[warm_up, 1.2 + np.random.default_rng(3).standard_normal(30)]
    with pytest.raises(ValueError, match=r"^The Holt-Winters warm-up window has zero \(or non-finite\) variance"):
        ControlChart().calculate_limits(y, target=0.0)


class TestControlChartMissingValues:
    """NaN handling at the start of a Holt-Winters series. Regression tests for #557.

    Row 0 has no one-step-ahead error, so a gap starting at index 1 has no error history
    to impute from. Its NaN error used to spread through every later row: first the
    `max(0.0, resids)` guard turned that into a zero scale (limits of zero width), then
    the fit raised. Such a row now carries the forecast forward, so the series fits. A
    series with no finite observation to forecast against must still raise, never
    collapse the limits or leak a RuntimeWarning.
    """

    @staticmethod
    def _series(n: int = 40, seed: int = 42) -> np.ndarray:
        """Return a well-behaved N(100, 2) series, deterministic across platforms."""
        return np.random.default_rng(seed).normal(100, 2, n)

    def test_clean_series_is_unaffected(self) -> None:
        """The fix must not move the answer for data with no missing values."""
        cc = ControlChart(style="robust", variant="HW")
        cc.calculate_limits(self._series(), ld_1=0.4, ld_2=0.7)
        assert cc.s == pytest.approx(2.305649, abs=1e-6)
        assert cc.target == pytest.approx(99.933, abs=1e-3)

    def test_single_nan_at_the_start_still_fits(self) -> None:
        """One missing value leaves enough finite history for the recursion to recover."""
        y = self._series()
        y[0] = np.nan
        cc = ControlChart(style="robust", variant="HW")
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            cc.calculate_limits(y, ld_1=0.4, ld_2=0.7)

        assert cc.s == pytest.approx(2.302721, abs=1e-6)
        assert cc._delta_UCL_3sigma > cc._delta_LCL_3sigma

    def test_single_nan_at_index_1_fits(self) -> None:
        """A lone gap at index 1 used to make the whole fit raise; gaps at 0 or 2 never did."""
        y = self._series()
        y[1] = np.nan
        cc = ControlChart(style="robust", variant="HW")
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            cc.calculate_limits(y, ld_1=0.4, ld_2=0.7)

        assert cc.s == pytest.approx(2.362464, abs=1e-6)
        # Nothing is invented for the missing row: its error and cleaned value stay NaN.
        assert np.isnan(cc.df["error"][1])
        assert np.isnan(cc.df["y_star"][1])

    def test_leading_gap_carries_the_forecast_forward(self) -> None:
        """Rows 1-3 missing: the level follows the trend, trend and scale are held."""
        y = self._series()
        y[:4] = np.nan
        cc = ControlChart(style="robust", variant="HW")
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            cc.calculate_limits(y, ld_1=0.4, ld_2=0.7)

        df = cc.df
        for i in (1, 2, 3):
            assert df["alpha_hat"][i] == df["alpha_hat"][i - 1] + df["beta_hat"][i - 1]
            assert df["beta_hat"][i] == df["beta_hat"][i - 1]
            assert df["sigma_hat"][i] == df["sigma_hat"][i - 1]
        assert df["error"][1:4].isna().all()
        # The limits are estimated, not collapsed: close to the clean series' 2.306.
        assert cc.s == pytest.approx(2.237908, abs=1e-6)
        assert cc._delta_UCL_3sigma > cc._delta_LCL_3sigma

    def test_a_gap_carries_the_forecast_forward_and_the_next_error_is_from_it(self) -> None:
        """From the target 100 with no trend, rows 1 and 4 are worked by hand from the recursion of the paper.

        Rows 2 and 3 are missing. Row 1 is within 2 scales of its forecast, so it is not cleaned: the level moves
        0.4 of its error, and the trend is 0.7 of that move. The forecast of row 4 is the level three trends on.
        """
        y = self._series()
        y[2:4] = np.nan
        cc = ControlChart(style="robust", variant="HW")
        cc.calculate_limits(y, target=100.0, sigma=2.0, ld_1=0.4, ld_2=0.7)
        move = 0.4 * (y[1] - 100.0)
        level, trend = 100.0 + move, 0.7 * move
        assert cc.df["alpha_hat"][1:4].tolist() == pytest.approx([level, level + trend, level + 2 * trend])
        assert cc.df["beta_hat"][1:4].tolist() == pytest.approx([trend] * 3)
        assert cc.df[["error", "y_star"]][2:4].isna().all(axis=None)
        assert cc.df["error"][4] == pytest.approx(y[4] - (level + 3 * trend))

    @pytest.mark.parametrize("seed", range(5))
    def test_a_long_gap_leaves_the_chart_of_the_series_without_it(self, seed: int) -> None:
        """Forty of 300 rows missing: the level left the gap hundreds of units away, and was 35 away 20 rows on."""
        y = np.random.default_rng(seed).normal(50, 2, 300)
        with_gap = y.copy()
        with_gap[80:120] = np.nan
        whole, gapped = ControlChart(), ControlChart()
        whole.calculate_limits(y, ld_1=0.4, ld_2=0.7)
        gapped.calculate_limits(with_gap, ld_1=0.4, ld_2=0.7)
        apart = (gapped.df["alpha_hat"] - whole.df["alpha_hat"]).abs()
        assert apart[160:].max() < 0.1
        assert gapped.target == pytest.approx(whole.target, abs=0.3)
        assert gapped.s == pytest.approx(whole.s, rel=0.2)

    def test_no_finite_observation_to_forecast_still_raises(self) -> None:
        """Only y[0] is finite: the scale is undefined, reported as an error, not a warning."""
        y = np.r_[100.0, np.full(39, np.nan)]
        cc = ControlChart(style="robust", variant="HW")
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(ValueError, match=r"none of the \d+ training-sample errors is finite"):
                cc.calculate_limits(y, target=100.0, sigma=2.0, ld_1=0.4, ld_2=0.7)


@pytest.mark.parametrize(
    "errors",
    [[np.nan, np.nan, np.nan], [None, None, None], [0.0, 0.0, 0.0, 1.5]],
    ids=["no-finite-error", "missing-as-none", "zero-median-absolute-error"],
)
def test_training_error_radicand_is_nan_when_undefined(errors: list[float]) -> None:
    """An undefined tau^2 is NaN, so a lambda-grid cell without one cannot win the search (#557)."""
    assert np.isnan(_training_error_radicand(pd.Series(errors)))


def test_scale_estimate_rejects_errors_without_usable_spread() -> None:
    """Mostly-zero training errors have a zero median: the scale is reported as undefined, not zero (#557)."""
    message = (
        r"^The control-chart scale estimate is undefined \(tau\^2 = nan\), so the control limits would have "
        r"zero width\. Supply more representative data, or pass an explicit positive 'sigma'\.$"
    )
    with pytest.raises(ValueError, match=message):
        _tau_from_training_errors(pd.Series([0.0, 0.0, 0.0, 1.5]))


def test_scale_estimate_rejects_a_spread_that_underflows_to_zero() -> None:
    """Errors near 1e-200: (1.48 x 2e-200)^2 is below the smallest double, 5e-324, so tau^2 is 0.0."""
    with pytest.raises(ValueError, match=r"tau\^2 = 0\.0\)"):
        _tau_from_training_errors(pd.Series([1e-200, -2e-200, 3e-200]))


def test_hw_grid_search_with_no_usable_cell_raises(monkeypatch) -> None:
    """When every lambda pair leaves tau^2 undefined, the search reports it instead of picking a NaN cell."""
    monkeypatch.setattr(control_charts, "_training_error_radicand", lambda _errors: float("nan"))
    y = 50.0 + np.random.default_rng(5).standard_normal(40)
    message = (
        r"^The Holt-Winters lambda grid search produced no usable residuals; the input is likely constant, "
        r"too short, or entirely missing\. Supply more representative data, or pass an explicit positive 'sigma'\.$"
    )
    with pytest.raises(ValueError, match=message):
        ControlChart(style="robust", variant="HW").calculate_limits(y)


#: Series the Holt-Winters chart cannot take a scale from: constant, with pinned lambdas (the
#: training errors have a zero median), with a lambda grid search (no usable cell), shorter than
#: the warm-up (zero standard deviation), and a single sample (undefined standard deviation).
NO_SPREAD_CASES = [
    pytest.param([100.0] * 30, {"ld_1": 0.2, "ld_2": 0.7}, id="pinned-lambdas"),
    pytest.param([100.0] * 30, {}, id="grid-search"),
    pytest.param([100.0] * 8, {}, id="small-sample"),
    pytest.param([100.0], {}, id="one-sample"),
]


@pytest.mark.parametrize(("y", "kwargs"), NO_SPREAD_CASES)
def test_hw_uses_a_given_sigma_when_the_data_have_no_spread(y: list[float], kwargs: dict) -> None:
    """A known scale gives finite limits of width 3 sigma where the data alone cannot estimate one."""
    cc = ControlChart(style="robust", variant="HW")
    cc.calculate_limits(pd.Series(y, dtype=float), sigma=1.0, **kwargs)
    assert cc.s == 1.0
    assert cc._tau == 1.0
    assert cc.target == 100.0


@pytest.mark.parametrize(("y", "kwargs"), NO_SPREAD_CASES)
def test_hw_without_sigma_rejects_data_with_no_spread(y: list[float], kwargs: dict) -> None:
    """Without a known scale, a series with no spread raises rather than giving zero-width or NaN limits."""
    with pytest.raises(ValueError, match="sigma"):
        ControlChart(style="robust", variant="HW").calculate_limits(pd.Series(y, dtype=float), **kwargs)


def test_hw_grid_search_with_no_usable_cell_fits_the_default_lambdas_with_sigma() -> None:
    """The data cannot choose the lambdas, so the chart stores the defaults it fitted with."""
    cc = ControlChart(style="robust", variant="HW")
    cc.calculate_limits(pd.Series([100.0] * 30), sigma=2.0)
    assert (cc.ld_1, cc.ld_2) == (0.5, 0.8)
    assert (cc._delta_UCL_3sigma, cc._delta_LCL_3sigma) == (6.0, -6.0)


@pytest.mark.parametrize(("pinned", "fitted"), [({"ld_1": 0.3}, (0.3, 0.8)), ({"ld_2": 0.3}, (0.5, 0.3))])
def test_hw_grid_search_with_no_usable_cell_keeps_a_pinned_lambda(pinned: dict, fitted: tuple) -> None:
    """Only the lambda that was not pinned takes its default, 0.5 for lambda_1 or 0.8 for lambda_2."""
    cc = ControlChart(style="robust", variant="HW")
    cc.calculate_limits(pd.Series([100.0] * 30), sigma=2.0, **pinned)
    assert (cc.ld_1, cc.ld_2) == fitted


@pytest.mark.parametrize("pinned", ["ld_1", "ld_2"])
def test_hw_keeps_a_lambda_pinned_on_its_own_and_searches_the_other(pinned: str) -> None:
    """A pinned lambda is kept; the other is the grid value, 0.1 to 0.9, whose fit has the smallest tau.

    Pinning one lambda used to be ignored: both were searched, and the pinned value replaced.
    """
    y = 50.0 + np.random.default_rng(1).standard_normal(60)
    searched = "ld_2" if pinned == "ld_1" else "ld_1"
    cc = ControlChart()
    cc.calculate_limits(y, **{pinned: 0.65})
    assert getattr(cc, pinned) == 0.65
    taus = {}
    for value in (0.1, 0.3, 0.5, 0.7, 0.9):
        both = ControlChart()
        both.calculate_limits(y, **{pinned: 0.65, searched: value})
        taus[value] = both._tau
    assert getattr(cc, searched) == pytest.approx(min(taus, key=taus.get))
    assert cc._tau == pytest.approx(min(taus.values()))


def test_hw_small_sample_keeps_a_given_target_and_the_data_median() -> None:
    """Below the warm-up length a given target and sigma are used; the data median is still recorded."""
    cc = ControlChart(style="robust", variant="HW")
    cc.calculate_limits(pd.Series([1.0, 2.0, 4.0]), target=3.0, sigma=0.5)
    assert (cc.target, cc.s, cc._tau, cc._target_calculated_best) == (3.0, 0.5, 0.5, 2.0)


def test_hw_given_sigma_keeps_the_scale_estimated_from_usable_data() -> None:
    """A given sigma is the fallback scale, not a replacement: data with spread keep their own tau."""
    y = pd.Series(50.0 + np.random.default_rng(7).standard_normal(40))
    cc = ControlChart()
    cc.calculate_limits(y, ld_1=0.4, ld_2=0.7, sigma=10.0)
    training_errors = cc.df["error"].iloc[cc.train_samples]
    assert cc.s == 10.0
    assert cc._tau == _tau_from_training_errors(training_errors)
    assert cc._tau < 2.0


def test_scale_estimate_returns_a_given_sigma_only_for_errors_without_usable_spread() -> None:
    """The fallback applies to finite errors with no spread; errors that are all missing still raise."""
    assert _tau_from_training_errors(pd.Series([0.0, 0.0, 0.0, 1.5]), sigma=2.0) == 2.0
    usable = pd.Series([0.5, -1.0, 0.3, 1.2])
    assert _tau_from_training_errors(usable, sigma=2.0) == _tau_from_training_errors(usable)
    message = (
        r"^The control-chart scale estimate is undefined: none of the 3 training-sample errors is finite, so the "
        r"series has no finite observation in its training period to forecast against\. Supply a series with more "
        r"finite values\.$"
    )
    with pytest.raises(ValueError, match=message):
        _tau_from_training_errors(pd.Series([np.nan] * 3), sigma=2.0)


def test_calculate_limits_accepts_s_as_a_deprecated_alias_for_sigma() -> None:
    """``s=`` warns and gives the same fit as ``sigma=``; giving both is rejected."""
    y = pd.Series(50.0 + np.random.default_rng(8).standard_normal(40))
    with_sigma, with_s = ControlChart(), ControlChart()
    with_sigma.calculate_limits(y, target=50.0, sigma=2.0)
    message = (
        r"^process_improve\.monitoring\.control_charts\.ControlChart\.calculate_limits\(s=\.\.\.\) is deprecated "
        r"since 2\.2\.0 and will be removed in 3\.0; use ControlChart\.calculate_limits\(sigma=\.\.\.\) instead\.$"
    )
    with pytest.warns(DeprecationWarning, match=message) as record:
        with_s.calculate_limits(y, target=50.0, s=2.0)
    # Attributed to the caller of calculate_limits, not to a line of the module itself.
    assert record[0].filename != control_charts.__file__
    _assert_same(with_s.df, with_sigma.df, "df")
    assert (with_s.s, with_s._tau, with_s.ld_1, with_s.ld_2) == (
        with_sigma.s,
        with_sigma._tau,
        with_sigma.ld_1,
        with_sigma.ld_2,
    )
    message = r"^calculate_limits\(\) got both 'sigma' and its deprecated alias 's'; pass only 'sigma'\.$"
    with pytest.raises(ValueError, match=message):
        ControlChart().calculate_limits(y, sigma=2.0, s=2.0)


def test_control_chart_tool_reports_a_short_constant_series_as_an_error() -> None:
    """Below the warm-up length a constant series is reported, as a long one is, not charted with zero width."""
    result = execute_tool_call("control_chart", {"values": [5.0] * 6})
    assert result == {
        "error": "The control-chart scale estimate is undefined (standard deviation = 0.0 over 6 samples), so the "
        "control limits would have zero width. Supply more representative data, or pass an explicit positive 'sigma'."
    }
