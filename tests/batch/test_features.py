import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import trapezoid

from process_improve.batch import features
from process_improve.batch.features import cross

# General


@pytest.fixture(scope="module")
def batch_data() -> pd.DataFrame:
    """Return a small example of a batch data set."""
    folder = pathlib.Path(__file__).parents[2] / "src" / "process_improve" / "datasets" / "batch"
    return pd.read_csv(
        folder / "batch-fake-data.csv",
        index_col=1,
        header=0,
    )
    # return


def test_verify_file(batch_data: pd.DataFrame) -> None:
    """Verify the batch data file was loaded correctly."""
    df = batch_data
    assert df.shape[0] == 501
    assert df.shape[1] == 5


def test_corner_cases(batch_data: pd.DataFrame) -> None:
    """Certain corner cases: to ensure coverage."""
    df = batch_data
    data = df.set_index(pd.to_datetime(df["DateTime"])).drop("DateTime", axis=1)
    step1 = features.f_mean(data).reset_index()

    # Tests removal of internal columns.
    _, tags, *_ = features._prepare_data(step1)
    assert "__phase_grouper__" not in tags
    assert "__batch_grouper__" not in tags

    # Test calling a single tag name
    assert features.f_mean(data, tags="Temp1").loc[:, "Temp1_mean"].values[0] == pytest.approx(-19.482056, rel=1e-7)


def test_age_col_specification(batch_data: pd.DataFrame) -> None:
    """Some features, like slopes, need to know a value from the x-axis: age_col."""
    df = batch_data
    df = df.drop("DateTime", axis=1)

    # Check that the index is currently the time-tag
    assert df.index.name == "UCI_minutes"

    # This test is for the case when the time_tag is NOT the index. So reset that:
    df = df.reset_index()
    slopes = features.f_slope(df, x_axis_tag="UCI_minutes", tags=["Temp1", "Temp2"], age_col="UCI_minutes")
    assert slopes.shape == (1, 2)


def test_default_tags_exclude_the_batch_and_phase_columns() -> None:
    """With no tags given, every column but the batch and phase identifiers is summarized per batch and phase."""
    data = pd.DataFrame(
        {
            "Batch": [1, 1, 1, 1, 2, 2],
            "Phase": ["heat", "heat", "hold", "hold", "heat", "hold"],
            "temp": [10.0, 20.0, 30.0, 50.0, 5.0, 7.0],
        }
    )
    means = features.f_mean(data, batch_col="Batch", phase_col="Phase")
    assert list(means.columns) == ["temp_mean"]
    assert means["temp_mean"].to_dict() == {(1, "heat"): 15.0, (1, "hold"): 40.0, (2, "heat"): 5.0, (2, "hold"): 7.0}


def test_a_feature_leaves_the_callers_dataframe_unchanged() -> None:
    """The fake batch and phase grouping columns go on a copy, not on the caller's frame (#513)."""
    data = pd.DataFrame({"temp": [10.0, 20.0, 30.0], "time": [0.0, 1.0, 2.0]})
    before = data.copy()

    features.f_mean(data, tags=["temp"])
    features.f_area(data, time_tag="time", tags=["temp"])

    pd.testing.assert_frame_equal(data, before)


def test_slope_against_an_x_axis_column_of_the_batch() -> None:
    """Without age_col the x-axis is read from the batch's own column; with all tags it includes itself (slope 1)."""
    ramps = pd.DataFrame(
        {
            "Batch": [1] * 4 + [2] * 4,
            "time": [0.0, 1.0, 2.0, 3.0] * 2,
            "temp": [10.0, 12.0, 14.0, 16.0, 9.0, 6.0, 3.0, 0.0],
        }
    )
    slopes = features.f_slope(ramps, x_axis_tag="time", batch_col="Batch").droplevel("__phase_grouper__")
    assert slopes.to_dict() == {"time_slope": {1: 1.0, 2: 1.0}, "temp_slope": {1: 2.0, 2: -3.0}}


def test_data_preprocessing(batch_data: pd.DataFrame) -> None:
    """Simple tests regarding the mean, median, etc. Location-based features."""

    df = batch_data
    df = df.set_index(pd.to_datetime(df["DateTime"])).drop("DateTime", axis=1)
    data = df["Temp1"]
    assert features.f_mean(data).values[0] == pytest.approx([-19.482056], rel=1e-7)

    data = df["Temp2"]
    data.name = None
    assert features.f_mean(data).values[0] == pytest.approx([-47.649381], rel=1e-7)


# Location-based features
# ------------------------------------------
def test_location_features(batch_data: pd.DataFrame) -> None:
    """Simple tests regarding the mean, median, etc. Location-based features."""

    assert features.f_mean(batch_data, tags=["Temp1", "Temp2", "Pressure1"], batch_col="Batch").loc[1].values[
        0
    ] == pytest.approx([-16.71597254, -47.60084668, 0.41766206], abs=1e-7)

    assert features.f_median(batch_data, tags=["Temp1", "Temp2", "Pressure1"], batch_col="Batch").loc[1].values[
        0
    ] == pytest.approx([-25.63, -47.78, 0.33330592], abs=1e-7)


# Scale-based features
# ------------------------------------------
def test_scale_features(batch_data: pd.DataFrame) -> None:
    """Simple tests regarding the scale-based features."""

    assert features.f_std(batch_data, tags=["Temp1", "Temp2", "Pressure1"], batch_col="Batch").values[
        0
    ] == pytest.approx([23.19985051, 1.321310847, 1.691319825], rel=1e-7)
    assert features.f_iqr(batch_data, tags=["Temp1", "Temp2", "Pressure1"], batch_col="Batch").values[
        0
    ] == pytest.approx([27.54, 1.85, 0.06666118399999998], rel=1e-7)


def test_f_robust_mad(batch_data: pd.DataFrame) -> None:
    """f_robust_mad returns a positive robust scale estimate per tag and batch."""
    tags = ["Temp1", "Temp2", "Pressure1"]
    mad = features.f_robust_mad(batch_data, tags=tags, batch_col="Batch")
    std = features.f_std(batch_data, tags=tags, batch_col="Batch")
    assert list(mad.columns) == ["Temp1_robust_mad", "Temp2_robust_mad", "Pressure1_robust_mad"]
    assert mad.shape == std.shape
    assert (mad.values > 0).all()


def test_scale_features_omit_a_missing_value_alike() -> None:
    """f_iqr omits a missing value, as f_std and f_robust_mad do, instead of returning NaN for the batch (#513)."""
    data = pd.DataFrame({"Batch": [1, 1, 1, 1, 1], "temp": [1.0, 2.0, np.nan, 3.0, 4.0]})
    complete = data.dropna()
    for feature in (features.f_iqr, features.f_std, features.f_robust_mad):
        with_gap = feature(data, tags=["temp"], batch_col="Batch").iloc[0, 0]
        without = feature(complete, tags=["temp"], batch_col="Batch").iloc[0, 0]
        assert with_gap == pytest.approx(without), feature.__name__
    assert features.f_iqr(data, tags=["temp"], batch_col="Batch").iloc[0, 0] == pytest.approx(1.5)


def test_f_agemin_agemax(batch_data: pd.DataFrame) -> None:
    """f_agemin / f_agemax report the index label where the min / max occurs."""
    agemin = features.f_agemin(batch_data, tags=["Temp1"], batch_col="Batch")
    agemax = features.f_agemax(batch_data, tags=["Temp1"], batch_col="Batch")
    assert list(agemin.columns) == ["Temp1_agemin"]
    assert list(agemax.columns) == ["Temp1_agemax"]

    # Cross-check the first batch against the raw data.
    first_batch = batch_data["Batch"].iloc[0]
    sub = batch_data[batch_data["Batch"] == first_batch]
    assert agemin.iloc[0, 0] == sub["Temp1"].idxmin()
    assert agemax.iloc[0, 0] == sub["Temp1"].idxmax()


@pytest.mark.filterwarnings("ignore:f_agemin and f_agemax return the index label:UserWarning")
@pytest.mark.parametrize("index", [None, pd.date_range("2026-01-01", periods=8, freq="h")], ids=["row", "datetime"])
def test_f_agemin_agemax_are_nan_for_a_tag_never_measured_in_a_batch(index: pd.DatetimeIndex | None) -> None:
    """A batch whose tag is all missing has no age at its extreme: NaN, as f_min and f_max give, not an error (#1184).

    A missing value inside a batch is skipped, as f_min skips it.
    """
    data = pd.DataFrame(
        {"Batch": ["B1"] * 4 + ["B2"] * 4, "temp": [3.0, np.nan, 1.0, 5.0, *[np.nan] * 4], "flow": np.arange(8.0)},
        index=index,
    )
    labels = data.index
    for feature, extreme, at in [(features.f_agemin, features.f_min, 2), (features.f_agemax, features.f_max, 3)]:
        ages = feature(data, tags=["temp", "flow"], batch_col="Batch").droplevel("__phase_grouper__")
        values = extreme(data, tags=["temp"], batch_col="Batch").droplevel("__phase_grouper__")
        name = feature.__name__.removeprefix("f_")
        assert ages.loc["B1", f"temp_{name}"] == labels[at], feature.__name__
        assert pd.isna(ages.loc["B2", f"temp_{name}"]), feature.__name__
        assert pd.isna(values.iloc[1, 0]), extreme.__name__
        assert list(ages[f"flow_{name}"]) == list(labels[[0, 4]] if name == "agemin" else labels[[3, 7]])


def _stacked_batches() -> pd.DataFrame:
    """Three batches stacked under one running index, sampled every 0.5 h; the extremes are placed by hand."""
    flow = [1.0, 2.0, 9.0, 4.0, 3.0, 0.5], [2.0, 8.0, 1.0, 5.0], [0.0, 1.0, 2.0, 3.0, 7.0]
    return pd.concat(
        [
            pd.DataFrame({"batch": name, "hour": 0.5 * np.arange(len(v)), "flow": v})
            for name, v in zip("ABC", flow, strict=True)
        ],
        ignore_index=True,
    )


def test_f_agemin_agemax_with_age_col_give_the_age_within_the_batch() -> None:
    """The age is read off the batch's own time column, by hand from the values above (BAT-05)."""
    stacked = _stacked_batches()
    for data in (stacked, stacked.sample(frac=1.0, random_state=1), stacked.set_index("hour")):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            highest = features.f_agemax(data, tags=["flow"], batch_col="batch", age_col="hour")
            lowest = features.f_agemin(data, tags=["flow"], batch_col="batch", age_col="hour")
        assert highest["flow_agemax"].tolist() == [1.0, 0.5, 2.0]
        assert lowest["flow_agemin"].tolist() == [2.5, 1.0, 0.0]


def test_f_agemax_without_age_col_says_when_the_label_is_not_an_age() -> None:
    """Labels that run on from batch to batch are still returned, with a warning; labels that restart are ages."""
    stacked = _stacked_batches()
    with pytest.warns(UserWarning, match="Pass age_col"):
        assert features.f_agemax(stacked, tags=["flow"], batch_col="batch")["flow_agemax"].tolist() == [2, 7, 14]

    restarting = stacked.set_index(stacked.groupby("batch").cumcount())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ages = features.f_agemax(restarting, tags=["flow"], batch_col="batch")
        features.f_agemax(stacked.query("batch == 'B'"), tags=["flow"], batch_col="batch")
        features.f_agemax(stacked, tags=["flow"])  # one batch: the label is its row number
    assert ages["flow_agemax"].tolist() == [2, 1, 4]


def test_age_col_can_be_a_level_of_the_index_and_a_tag() -> None:
    """The level's value is the age, not the whole label, and a tag that is also the age is kept."""
    stacked = _stacked_batches()
    by_level = stacked.set_index(["batch", "hour"]).assign(bid=stacked["batch"].to_numpy())
    highest = features.f_agemax(by_level, tags=["flow"], batch_col="bid", age_col="hour")
    assert highest["flow_agemax"].tolist() == [1.0, 0.5, 2.0]

    both = features.f_agemin(stacked, tags=["hour", "flow"], batch_col="batch", age_col="hour")
    assert list(both.columns) == ["hour_agemin", "flow_agemin"]
    assert both["hour_agemin"].tolist() == [0.0, 0.0, 0.0]
    assert both["flow_agemin"].tolist() == [2.5, 1.0, 0.0]

    series = pd.Series([1.0, 5.0, 2.0], index=pd.date_range("2026-01-01", periods=3, name="when"), name="flow")
    assert features.f_agemax(series, age_col="when").iloc[0, 0] == series.index[1]


def test_f_agemax_refuses_an_age_col_that_is_not_there() -> None:
    """A mistyped age_col would otherwise give the index label in silence."""
    with pytest.raises(KeyError, match="age_col 'hours' is neither a column nor a level of the index"):
        features.f_agemax(_stacked_batches(), tags=["flow"], batch_col="batch", age_col="hours")


# Shape-based features
# ------------------------------------------
def test_shape_features(batch_data: pd.DataFrame) -> None:
    """Test slope-based shape features."""
    slopes = features.f_slope(
        batch_data,
        x_axis_tag="UCI_minutes",
        tags=["Temp1", "Temp2"],
        batch_col="Batch",
        age_col="UCI_minutes",
    )
    # Actual values checked against Datamore's robust linear regression fitting tool
    assert slopes.iloc[0]["Temp1_slope"] == pytest.approx(+0.009564041, rel=1e-7)
    assert slopes.iloc[1]["Temp1_slope"] == pytest.approx(+0.004404998, rel=1e-7)
    assert slopes.iloc[0]["Temp2_slope"] == pytest.approx(-0.000292716, rel=1e-7)
    assert slopes.iloc[1]["Temp2_slope"] == pytest.approx(+0.002852301, rel=1e-7)


# Cumulative features
def test_sum_features(batch_data: pd.DataFrame) -> None:
    """Simple tests regarding the area.

    Values were calculated manually in Excel.
    """

    assert features.f_sum(batch_data, tags=["Temp1", "Temp2", "Pressure1"]).values[0] == pytest.approx(
        [-9760.51, -23872.34, 222.781677], rel=1e-9
    )
    assert features.f_sum(
        batch_data,
        tags=["Temp1", "Temp2", "Pressure1"],
        batch_col="Batch",
    ).values[0] == pytest.approx([-7304.88, -20801.57, 182.5183], rel=1e-6)

    assert features.f_area(
        batch_data,
        tags=["Temp1", "Temp2", "Pressure1"],
        batch_col="Batch",
        time_tag="UCI_minutes",
    ).values[0] == pytest.approx([-73095.6162, -207910.839, 1648.069279], rel=1e-7)


@pytest.mark.parametrize("as_index", [False, True], ids=["time-column", "time-index"])
def test_f_area_on_a_datetime_axis_is_in_value_seconds(as_index: bool) -> None:
    """A datetime or timedelta axis is measured in seconds: 2.0 for 3 minutes gives 360, not a timedelta (#513)."""
    data = pd.DataFrame(
        {
            "Batch": [1, 1, 1, 1],
            "time": pd.to_datetime(["2026-01-01 00:00", "2026-01-01 00:01", "2026-01-01 00:02", "2026-01-01 00:03"]),
            "temp": [2.0, 2.0, 2.0, 2.0],
        }
    )
    if as_index:
        data = data.set_index("time")
    area = features.f_area(data, time_tag="time", tags=["temp"], batch_col="Batch")
    assert area.iloc[0, 0] == pytest.approx(360.0)

    in_columns = data.reset_index() if as_index else data
    elapsed = in_columns.assign(time=pd.to_timedelta([0, 1, 2, 3], unit="min"))
    assert features.f_area(elapsed, time_tag="time", tags=["temp"], batch_col="Batch").iloc[0, 0] == pytest.approx(
        360.0
    )
    minutes = in_columns.assign(time=[0.0, 1.0, 2.0, 3.0])
    assert features.f_area(minutes, time_tag="time", tags=["temp"], batch_col="Batch").iloc[0, 0] == pytest.approx(6.0)


# Extreme features
# ------------------------------------------
def test_extreme_features(batch_data: pd.DataFrame) -> None:
    """Simple tests regarding the extremum features."""

    assert features.f_min(batch_data, tags=["Temp1", "Temp2", "Pressure1"], batch_col="Batch").values[
        0
    ] == pytest.approx([-43.03, -49.92, 0.266644736], rel=1e-7)
    assert features.f_max(batch_data, tags=["Temp1", "Temp2", "Pressure1"], batch_col="Batch").values[
        0
    ] == pytest.approx([28.9, -42.14, 35.62373673], rel=1e-7)
    assert features.f_last(batch_data, tags=["Temp1", "Temp2", "Pressure1"], batch_col="Batch").values[
        0
    ] == pytest.approx([25.99, -47.45, 0.399967104], rel=1e-7)
    assert features.f_count(batch_data, tags=["Temp1", "Temp2", "Pressure1"], batch_col="Batch").values[
        0
    ] == pytest.approx([437, 437, 437], rel=1e-7)


# Cross (threshold crossing) helper and feature
# ------------------------------------------
def test_cross_rising() -> None:
    """cross() should find rising-edge threshold crossings."""
    series = pd.Series([-2, -1, 1, 2, 3], index=[0, 1, 2, 3, 4])
    result = cross(series, threshold=0, direction="rising")
    assert len(result) == 1
    assert result[0] == pytest.approx(1.5, abs=1e-6)


def test_cross_falling() -> None:
    """cross() should find falling-edge threshold crossings."""
    series = pd.Series([3, 2, 1, -1, -2], index=[0, 1, 2, 3, 4])
    result = cross(series, threshold=0, direction="falling")
    assert len(result) == 1
    assert result[0] == pytest.approx(2.5, abs=1e-6)


def test_cross_both_directions() -> None:
    """cross() with direction='cross' should find both rising and falling."""
    series = pd.Series([-1, 1, -1, 1], index=[0, 1, 2, 3])
    result = cross(series, threshold=0, direction="cross")
    assert len(result) == 3  # rising, falling, rising


def test_cross_only_index() -> None:
    """cross() with only_index=True should return integer indices."""
    series = pd.Series([-1, 1, 2], index=[10, 20, 30])
    result = cross(series, threshold=0, direction="rising", only_index=True)
    assert len(result) == 1
    assert result[0] == 0  # 0-based index


def test_cross_first_point_only() -> None:
    """cross() with first_point_only=True should return only the first crossing."""
    series = pd.Series([-1, 1, -1, 1], index=[0, 1, 2, 3])
    result = cross(series, threshold=0, direction="cross", first_point_only=True)
    # Should return a single value, not an array of 3
    assert np.isscalar(result) or len(result) == 1


def test_cross_with_nan() -> None:
    """cross() should handle NaN values by dropping them first."""
    series = pd.Series([-1, np.nan, 1, 2], index=[0, 1, 2, 3])
    result = cross(series, threshold=0, direction="rising")
    assert len(result) == 1


def test_cross_on_a_text_index_returns_positions() -> None:
    """An index that cannot be interpolated (text labels) gives the 0-based positions just before each crossing."""
    series = pd.Series([-1.0, 1.0, -1.0], index=["a", "b", "c"])
    np.testing.assert_array_equal(cross(series, threshold=0), [0, 1])


@pytest.mark.parametrize(
    ("tag", "exc", "match"),
    [
        (["temp"], TypeError, r"tag must be a string; got list\."),
        ("nope", KeyError, r"Desired tag \['nope'\] not found in the dataframe\."),
    ],
    ids=["tag-given-as-a-list", "tag-not-in-the-data"],
)
def test_f_crossing_needs_one_existing_tag(tag: object, exc: type, match: str) -> None:
    """f_crossing looks for one named tag and says which one it could not use."""
    data = pd.DataFrame({"Batch": [1, 1, 1], "time": [0.0, 1.0, 2.0], "temp": [-1.0, 0.5, 2.0]})
    with pytest.raises(exc, match=match):
        features.f_crossing(data, tag=tag, time_tag="time", batch_col="Batch")  # type: ignore[arg-type]


def test_f_crossing_with_batch_data(batch_data: pd.DataFrame) -> None:
    """f_crossing should find threshold crossings per batch."""
    df = batch_data
    result = features.f_crossing(
        df,
        tag="Temp1",
        time_tag="UCI_minutes",
        threshold=-25,
        direction="rising",
        batch_col="Batch",
    )
    assert result.shape[1] == 1  # one feature column
    assert "Temp1" in result.columns[0]


@pytest.mark.parametrize("only_index", [False, True], ids=["time-value", "index"])
def test_f_crossing_is_nan_for_a_batch_that_never_crosses(only_index: bool) -> None:
    """A batch with no crossing gets the documented NaN, not an empty array (#513)."""
    data = pd.DataFrame(
        {
            "Batch": [1, 1, 1, 2, 2, 2],
            "time": [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
            "temp": [-1.0, 1.0, 2.0, 5.0, 6.0, 7.0],
        }
    )
    crossing = features.f_crossing(data, tag="temp", time_tag="time", batch_col="Batch", only_index=only_index)
    by_batch = crossing["temp_cross-0"].droplevel("__phase_grouper__")
    assert by_batch[1] == (0 if only_index else 0.5)
    assert isinstance(by_batch[2], float)
    assert np.isnan(by_batch[2])


def test_f_elbow_returns_x_value(batch_data: pd.DataFrame) -> None:
    """f_elbow should return the x-axis value of the elbow per batch."""
    result = features.f_elbow(
        batch_data,
        x_axis_tag="UCI_minutes",
        tags=["Temp1"],
        batch_col="Batch",
    )
    assert result.shape[1] == 1
    assert "elbow" in str(result.columns[0])


def test_f_elbow_only_index(batch_data: pd.DataFrame) -> None:
    """f_elbow with only_index=True should return the elbow index."""
    result = features.f_elbow(
        batch_data,
        x_axis_tag="UCI_minutes",
        tags=["Temp1"],
        batch_col="Batch",
        only_index=True,
    )
    assert result.shape[1] == 1


def test_f_elbow_no_elbow_records_nan() -> None:
    """A straight line has no elbow; f_elbow should record np.nan, not a function."""
    n = 30
    straight_line = pd.DataFrame(
        {
            "Batch": ["B1"] * n,
            "time": np.arange(n, dtype=float),
            "signal": np.arange(n, dtype=float),
        }
    )
    result = features.f_elbow(
        straight_line,
        x_axis_tag="time",
        tags=["signal"],
        batch_col="Batch",
    )
    value = result.iloc[0, 0]
    assert isinstance(value, float)
    assert np.isnan(value)


@pytest.mark.parametrize("only_index", [False, True], ids=["x-value", "index"])
def test_f_elbow_records_nan_for_a_tag_never_measured_in_a_batch(only_index: bool) -> None:
    """A batch whose tag is all missing has no elbow, so it gets NaN while the other batch keeps its elbow."""
    n = 30
    x = np.arange(n, dtype=float)
    data = pd.DataFrame(
        {
            "Batch": ["B1"] * n + ["B2"] * n,
            "time": np.r_[x, x],
            "signal": np.r_[np.where(x < 15, 0.0, 2.0 * (x - 15)), np.full(n, np.nan)],
        }
    )
    elbows = features.f_elbow(data, x_axis_tag="time", tags=["signal"], batch_col="Batch", only_index=only_index)
    by_batch = elbows["signal_elbow"].droplevel("__phase_grouper__")
    assert by_batch["B1"] == 15.0  # x equals the sample index here, so both readings agree
    assert np.isnan(by_batch["B2"])


class TestFRupture:
    """Change-point detection via `ruptures` (#198)."""

    @staticmethod
    def _stepped(steps: dict[str, int], n_samples: int = 100) -> pd.DataFrame:
        """One batch per entry, each with a single step at the given position."""
        rng = np.random.default_rng(0)
        frames = [
            pd.DataFrame(
                {
                    "batch_id": batch_id,
                    "Temperature": np.concatenate([rng.normal(0, 0.1, step), rng.normal(5, 0.1, n_samples - step)]),
                    "Flat": 7.0,
                }
            )
            for batch_id, step in steps.items()
        ]
        return pd.concat(frames, ignore_index=True)

    def test_it_finds_a_known_step_exactly(self) -> None:
        steps = {"A": 40, "B": 70, "C": 25}
        found = features.f_rupture(
            self._stepped(steps), tags=["Temperature"], batch_col="batch_id", settings={"jump": 1}
        ).droplevel(-1)

        assert list(found.columns) == ["Temperature_rupture"]
        for batch_id, step in steps.items():
            assert found.loc[batch_id, "Temperature_rupture"] == (step,)

    def test_a_constant_tag_has_no_change_points(self) -> None:
        found = features.f_rupture(self._stepped({"A": 40}), tags=["Flat"], batch_col="batch_id")

        assert found.iloc[0, 0] == ()

    def test_the_trailing_sentinel_is_removed(self) -> None:
        """`ruptures` ends its result with the signal length, which is not a change point."""
        found = features.f_rupture(
            self._stepped({"A": 40}), tags=["Temperature"], batch_col="batch_id", settings={"jump": 1}
        )

        assert 100 not in found.iloc[0, 0]

    def test_counts_give_a_numeric_feature(self) -> None:
        """The documented way to get a column that fits in a model matrix."""
        found = features.f_rupture(
            self._stepped({"A": 40, "B": 70}), tags=["Temperature", "Flat"], batch_col="batch_id"
        ).droplevel(-1)

        counts = found.map(len)
        assert counts.loc["A", "Temperature_rupture"] == 1
        assert counts.loc["A", "Flat_rupture"] == 0

    def test_a_larger_penalty_returns_no_more_change_points(self) -> None:
        data = self._stepped({"A": 40})
        found = [
            len(
                features.f_rupture(
                    data, tags=["Temperature"], batch_col="batch_id", settings={"penalty": penalty, "jump": 1}
                ).iloc[0, 0]
            )
            for penalty in (1.0, 10.0, 1000.0)
        ]

        assert found == sorted(found, reverse=True), f"expected monotone, got {found}"

    def test_the_default_penalty_adapts_to_the_signal_length(self) -> None:
        """`None` means log(n); a fixed 100.0 finds nothing under the bounded rbf cost."""
        data = self._stepped({"A": 40}, n_samples=100)

        adaptive = features.f_rupture(data, tags=["Temperature"], batch_col="batch_id", settings={"jump": 1})
        fixed = features.f_rupture(
            data, tags=["Temperature"], batch_col="batch_id", settings={"penalty": 100.0, "jump": 1}
        )

        assert adaptive.iloc[0, 0] == (40,)
        assert fixed.iloc[0, 0] == ()

    def test_a_signal_too_short_to_split_returns_empty(self) -> None:
        tiny = pd.DataFrame({"batch_id": ["A", "A", "A"], "T": [1.0, 2.0, 3.0]})

        assert features.f_rupture(tiny, tags=["T"], batch_col="batch_id").iloc[0, 0] == ()

    def test_missing_data_returns_empty_rather_than_raising(self) -> None:
        signal = np.concatenate([np.zeros(50), [np.nan], np.ones(49) * 5])
        data = pd.DataFrame({"batch_id": "A", "T": signal})

        assert features.f_rupture(data, tags=["T"], batch_col="batch_id").iloc[0, 0] == ()

    def test_an_unrecognized_setting_is_rejected(self) -> None:
        """`pen` is the ruptures spelling; this function takes `penalty`."""
        with pytest.raises(ValueError, match=r"unrecognized settings \['pen'\]"):
            features.f_rupture(
                self._stepped({"A": 40}), tags=["Temperature"], batch_col="batch_id", settings={"pen": 1}
            )

    @pytest.mark.dataset
    def test_it_runs_on_the_dryer_data(self) -> None:
        folder = pathlib.Path(__file__).parents[2] / "src" / "process_improve" / "datasets" / "batch"
        dryer = pd.read_csv(folder / "dryer.csv")
        subset = dryer[dryer["batch_id"].isin(dryer["batch_id"].unique()[:3])]

        found = features.f_rupture(subset, tags=["DryerTemp"], batch_col="batch_id").droplevel(-1)

        assert len(found) == 3
        # Every batch of this dryer run has structure to find, and the positions are
        # inside the batch rather than at its ends.
        for breaks in found["DryerTemp_rupture"]:
            assert len(breaks) > 0
            assert all(0 < position < len(subset) for position in breaks)


# Missing samples, phases, and the names of what is asked for
# ------------------------------------------
def _by_group(frame: pd.DataFrame) -> pd.Series:
    return frame.iloc[:, 0]


@pytest.mark.parametrize("units", [1.0, 1000.0])
def test_f_area_joins_the_measured_samples_across_a_gap(units: float) -> None:
    """The oracle is the trapezoidal rule over the measured samples alone, on an uneven time axis (BAT-20)."""
    time = np.array([0.0, 1.0, 1.5, 4.0, 5.0, 9.0])
    temp = units * np.array([2.0, 5.0, np.nan, np.nan, 3.0, 4.0])
    data = pd.DataFrame({"batch": 1, "time": time, "temp": temp, "flow": np.arange(6.0)})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        area = features.f_area(data, "time", ["temp", "flow"], "batch")
    seen = ~np.isnan(temp)
    assert area["temp_area"].iloc[0] == pytest.approx(trapezoid(temp[seen], time[seen]), rel=1e-12)
    assert area["flow_area"].iloc[0] == pytest.approx(trapezoid(np.arange(6.0), time), rel=1e-12)

    stamps = data.assign(time=pd.Timestamp("2026-01-01") + pd.to_timedelta(time, unit="min"))
    in_seconds = features.f_area(stamps, "time", ["temp"], "batch")
    assert in_seconds["temp_area"].iloc[0] == pytest.approx(60 * area["temp_area"].iloc[0], rel=1e-12)


def test_f_area_says_when_it_covers_a_part_of_the_batch() -> None:
    """A tag with no value at an end of the batch has the area of the part that was measured, and is named."""
    data = pd.DataFrame(
        {
            "batch": ["A"] * 4 + ["B"] * 4 + ["C"] * 4,
            "time": [0.0, 1.0, 2.0, 3.0] * 3,
            "temp": [np.nan, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, np.nan, *[np.nan] * 4],
        }
    )
    with pytest.warns(RuntimeWarning, match=r"measured part only: 'temp' \(2 batches\)"):
        area = _by_group(features.f_area(data, "time", ["temp"], "batch"))
    assert area.iloc[:2].tolist() == [4.0, 4.0]
    assert np.isnan(area.iloc[2])  # never measured


def test_f_area_of_the_phases_adds_up_to_the_batch() -> None:
    """The interval between two phases goes to the one that ends; a phase that comes back is not bridged (BAT-20)."""
    data = pd.DataFrame(
        {"batch": 1, "time": np.arange(10.0), "temp": 1.0, "phase": ["heat"] * 5 + ["hold"] * 3 + ["heat"] * 2}
    )
    by_phase = _by_group(features.f_area(data, "time", ["temp"], "batch", "phase"))
    assert by_phase.to_dict() == {(1, "heat"): 6.0, (1, "hold"): 3.0}  # heat: 0 to 5 and 8 to 9; hold: 5 to 8

    rng = np.random.default_rng(8)
    many = pd.DataFrame(
        {
            "batch": np.repeat([1, 2], 40),
            "time": np.r_[np.sort(rng.uniform(0, 9, 40)), np.sort(rng.uniform(0, 5, 40))],
            "temp": rng.normal(size=80),
            "phase": np.tile(np.repeat(["a", "b", "c", "d"], 10), 2),
        }
    )
    many.loc[[12, 13, 19, 20, 21, 55], "temp"] = np.nan
    parts = _by_group(features.f_area(many, "time", ["temp"], "batch", "phase")).groupby(level=0).sum()
    whole = [trapezoid(g["temp"], g["time"]) for _, g in many.dropna().groupby("batch")]
    assert parts.to_numpy() == pytest.approx(whole, rel=1e-12)


def test_f_area_of_a_phase_that_was_never_measured_and_ends_the_batch_is_nan() -> None:
    data = pd.DataFrame({"time": np.arange(4.0), "temp": [1.0, 1.0, np.nan, np.nan], "phase": list("aabb")})
    with pytest.warns(RuntimeWarning, match="measured part"):
        area = _by_group(features.f_area(data, "time", ["temp"], phase_col="phase"))
    assert area.iloc[0] == 1.0
    assert np.isnan(area.iloc[1])


@pytest.mark.parametrize(
    "call",
    [
        lambda data: features.f_area(data, time_tag="tme", tags=["temp"]),
        lambda data: features.f_slope(data, x_axis_tag="time", tags=["temp"], age_col="tme"),
        lambda data: features.f_crossing(data, tag="temp", time_tag="tme", threshold=1),
    ],
    ids=["f_area", "f_slope", "f_crossing"],
)
def test_a_mistyped_time_axis_is_refused(call: object) -> None:
    """The features were taken against the row number, in silence: an area of 9 where the truth is 90."""
    data = pd.DataFrame({"time": 10 * np.arange(10.0), "temp": 1.0})
    with pytest.raises(KeyError, match="The time axis 'tme' is neither a column nor a level of the index"):
        call(data)


@pytest.mark.parametrize("index", [pd.date_range("2026-01-01", periods=6, freq="min"), 60.0 * np.arange(6)])
def test_an_unnamed_index_that_holds_the_time_is_the_time_axis(index: object) -> None:
    """An index of dates or fractions without a name holds times, not row numbers: the area is against them."""
    heights = np.arange(6.0) ** 2
    area = features.f_area(pd.DataFrame({"y": heights}, index=index), time_tag="time", tags=["y"])
    assert area.iloc[0, 0] == pytest.approx(np.trapezoid(heights, 60.0 * np.arange(6)))


def test_f_slope_takes_an_x_axis_that_is_not_one_of_the_tags() -> None:
    """With T = 2t and P = 3t + 1, dP/dT is 1.5, against a column, a time axis or the index (BAT-19)."""
    time = np.arange(10.0)
    data = pd.DataFrame({"batch": 1, "time": time, "T": 2 * time, "P": 3 * time + 1})
    assert features.f_slope(data, "T", tags=["P"], batch_col="batch").to_dict("list") == {"P_slope": [1.5]}
    assert features.f_slope(data, "T", tags="P", age_col="time").to_dict("list") == {"P_slope": [1.5]}
    both = features.f_slope(data, "T", tags=["P", "T"], batch_col="batch")
    assert both.to_dict("list") == {"P_slope": [1.5], "T_slope": [1.0]}
    indexed = features.f_slope(data.set_index("T"), "T", tags=["P"], batch_col="batch")
    assert indexed.to_dict("list") == {"P_slope": [1.5]}
    with pytest.raises(KeyError, match="The x_axis_tag 'temp' is neither a column nor a level"):
        features.f_slope(data, "temp", tags=["P"])


def test_f_slope_takes_an_unnamed_index_as_index() -> None:
    data = pd.DataFrame({"P": [1.0, 4.0, 7.0]}, index=[0, 2, 4])
    assert features.f_slope(data, x_axis_tag="index", tags=["P"]).iloc[0, 0] == pytest.approx(1.5)


def test_f_slope_is_the_repeated_median_slope_its_docstring_names() -> None:
    """One wild value: Siegel's estimator, written out here, stays at 2; least squares does not."""
    x = np.array([0.0, 1.0, 2.5, 3.0, 4.0, 6.0, 7.0])
    y = 2 * x + np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 60.0])
    by_hand = np.median([np.median([(y[j] - y[i]) / (x[j] - x[i]) for j in range(7) if j != i]) for i in range(7)])
    slope = features.f_slope(pd.DataFrame({"x": x, "y": y}), "x", tags=["y"]).iloc[0, 0]
    assert slope == pytest.approx(by_hand, rel=1e-12)
    assert np.polyfit(x, y, 1)[0] > slope + 1
    assert "repeated-median slope" in features.f_slope.__doc__


@pytest.mark.parametrize(
    ("threshold", "name"),
    [
        (0, "cross-0"),
        (2.0, "cross-2"),
        (-25, "cross--25"),
        (1_000_000, "cross-1000000"),
        (0.5, "cross-0.5"),
        (0.9, "cross-0.9"),
        (-0.5, "cross--0.5"),
        (np.float64(0.1234567), "cross-0.1234567"),
    ],
)
def test_f_crossing_names_each_threshold(threshold: float, name: str) -> None:
    """A whole number keeps the name it had; 0.5 and 0.9 were both named cross-0 (BAT-21)."""
    data = pd.DataFrame({"time": [0.0, 1.0], "temp": [0.0, 1.0]})
    assert list(features.f_crossing(data, "temp", "time", threshold=threshold).columns) == [f"temp_{name}"]
