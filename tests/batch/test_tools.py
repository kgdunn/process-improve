"""Tests for the agent-callable wrappers in `process_improve.batch.tools`.

The wrappers in `batch/tools.py` were untested before this file existed. They
flatten a list of row-dicts into a DataFrame, call into `batch.features`, and
return a JSON-friendly result dict (or `{"error": ...}` on failure).
"""

from __future__ import annotations

import typing

import pytest

from process_improve.batch.tools import (
    _FEATURE_MAP,
    _TIME_FEATURE_MAP,
    ExtractBatchFeaturesInput,
    _BatchFeatureName,
    get_batch_tool_specs,
)
from process_improve.batch.tools import extract_batch_features as _extract_batch_features


def extract_batch_features(**kwargs):
    """Test-local convenience wrapper: build the pydantic input from kwargs.

    Lets the existing kwarg-style test call sites work unchanged after the
    ENG-04 / ENG-10 migration to ``input_model=`` on @tool_spec.
    """
    return _extract_batch_features(ExtractBatchFeaturesInput(**kwargs))


@pytest.fixture
def two_batch_timeseries() -> list[dict]:
    """Two batches, each with a few timepoints and two measurement tags."""
    return [
        {"batch": "B1", "time": 0.0, "temp": 100.0, "press": 1.0},
        {"batch": "B1", "time": 1.0, "temp": 102.0, "press": 1.1},
        {"batch": "B1", "time": 2.0, "temp": 104.0, "press": 1.2},
        {"batch": "B1", "time": 3.0, "temp": 106.0, "press": 1.3},
        {"batch": "B2", "time": 0.0, "temp": 200.0, "press": 2.0},
        {"batch": "B2", "time": 1.0, "temp": 198.0, "press": 2.1},
        {"batch": "B2", "time": 2.0, "temp": 196.0, "press": 2.2},
        {"batch": "B2", "time": 3.0, "temp": 194.0, "press": 2.3},
    ]


def test_extract_batch_features_default_features(two_batch_timeseries: list[dict]) -> None:
    """Defaults extract mean and std; result has one row per batch and 4 feature columns."""
    result = extract_batch_features(
        data=two_batch_timeseries,
        value_columns=["temp", "press"],
    )

    assert "error" not in result
    assert result["features_extracted"] == ["mean", "std"]
    assert result["n_batches"] == 2
    # 2 features x 2 tags = 4 feature columns.
    assert result["n_features"] == 4
    assert len(result["feature_matrix"]) == 2

    # Check the mean row for B1: temp mean is 103.0, press mean is 1.15
    by_batch = {row["batch"]: row for row in result["feature_matrix"]}
    assert by_batch["B1"]["temp_mean"] == pytest.approx(103.0)
    assert by_batch["B1"]["press_mean"] == pytest.approx(1.15)


@pytest.mark.parametrize("feature_name", sorted(_FEATURE_MAP))
def test_extract_batch_features_each_location_feature(two_batch_timeseries: list[dict], feature_name: str) -> None:
    """Every location-based feature in the documented mapping is dispatchable."""
    result = extract_batch_features(
        data=two_batch_timeseries,
        value_columns=["temp"],
        features=[feature_name],
    )

    assert "error" not in result
    assert result["features_extracted"] == [feature_name]
    assert result["n_batches"] == 2


def test_extract_batch_features_area_with_time_column(two_batch_timeseries: list[dict]) -> None:
    """Time-dependent feature 'area' computes correctly when a time_column is given."""
    result = extract_batch_features(
        data=two_batch_timeseries,
        value_columns=["temp"],
        features=["area"],
        time_column="time",
    )

    assert "error" not in result
    assert result["features_extracted"] == ["area"]
    assert result["n_batches"] == 2
    by_batch = {row["batch"]: row for row in result["feature_matrix"]}
    # Trapezoidal area for B1 temp: increases linearly 100 -> 106 over t=0..3, area = 309.0
    assert by_batch["B1"]["temp_area"] == pytest.approx(309.0)


def test_extract_batch_features_slope_with_time_column(two_batch_timeseries: list[dict]) -> None:
    """Time-dependent feature 'slope' is each tag's slope against the time column, per batch.

    The tool used to pass the time column as ``time_tag``, the name f_area uses,
    while f_slope calls it ``x_axis_tag``, so every slope request came back as
    ``{"error": "f_slope() got an unexpected keyword argument 'time_tag'"}``.
    """
    result = extract_batch_features(
        data=two_batch_timeseries,
        value_columns=["temp", "press"],
        features=["slope"],
        time_column="time",
    )

    assert "error" not in result
    by_batch = {row["batch"]: row for row in result["feature_matrix"]}
    # temp climbs 2 per unit time in B1 and falls 2 in B2; press rises 0.1 in both.
    assert by_batch["B1"]["temp_slope"] == pytest.approx(2.0)
    assert by_batch["B2"]["temp_slope"] == pytest.approx(-2.0)
    assert by_batch["B1"]["press_slope"] == pytest.approx(0.1)
    assert by_batch["B2"]["press_slope"] == pytest.approx(0.1)


def test_extract_batch_features_time_feature_without_time_column_returns_error(
    two_batch_timeseries: list[dict],
) -> None:
    """Time-dependent features without time_column yield an explicit error message."""
    result = extract_batch_features(
        data=two_batch_timeseries,
        value_columns=["temp"],
        features=["area"],
        # time_column intentionally omitted
    )

    assert "error" in result
    assert "time_column" in result["error"]


def test_extract_batch_features_unknown_feature_returns_error(
    two_batch_timeseries: list[dict],
) -> None:
    """An unknown feature name is rejected by the pydantic Literal contract.

    Pydantic validates the ``features`` list against the documented set of
    keys before the function body ever runs; the resulting ValidationError
    (a ValueError subclass) mentions the bad value and the allowed
    alternatives.
    """
    with pytest.raises(ValueError, match="bogus"):
        extract_batch_features(
            data=two_batch_timeseries,
            value_columns=["temp"],
            features=["bogus"],
        )


def test_the_feature_schema_lists_exactly_the_implemented_features() -> None:
    """The pydantic Literal and the two dispatch maps name the same features, so validated input always dispatches."""
    assert set(typing.get_args(_BatchFeatureName)) == set(_FEATURE_MAP) | set(_TIME_FEATURE_MAP)


def test_extract_batch_features_unvalidated_unknown_feature_returns_error(two_batch_timeseries: list[dict]) -> None:
    """A feature name that skipped validation is reported in-band, with the names that do exist."""
    spec = ExtractBatchFeaturesInput.model_construct(
        data=two_batch_timeseries, value_columns=["temp"], features=["bogus"], batch_column="batch", time_column=None
    )
    result = _extract_batch_features(spec)
    available = sorted([*_FEATURE_MAP, *_TIME_FEATURE_MAP])
    assert result == {"error": f"Unknown feature: 'bogus'. Available: {available}"}


def test_extract_batch_features_with_no_features_returns_an_empty_matrix(two_batch_timeseries: list[dict]) -> None:
    """An empty feature list is valid and extracts nothing, rather than failing on an empty concatenation."""
    result = extract_batch_features(data=two_batch_timeseries, value_columns=["temp"], features=[])
    assert result == {"feature_matrix": [], "n_batches": 0, "n_features": 0, "features_extracted": []}


def test_extract_batch_features_bad_data_returns_error() -> None:
    """Garbage inputs are rejected at the pydantic boundary or in-band as an error dict.

    The original single-row payload now fails the ``min_length=2`` constraint
    on ``data``; with two rows but a missing column, the underlying call
    raises a KeyError that surfaces as ``{"error": ...}``.
    """
    result = extract_batch_features(
        data=[{"batch": "B1"}, {"batch": "B2"}],
        value_columns=["nonexistent"],
    )

    assert "error" in result


def test_get_batch_tool_specs_lists_extract_batch_features() -> None:
    """The module-level convenience returns the registered tool spec."""
    specs = get_batch_tool_specs()
    names = {spec.get("name") for spec in specs}
    assert "extract_batch_features" in names


def test_feature_maps_documented_in_schema_match_implementations() -> None:
    """Sanity: every key in the maps must match a real `f_*` function (cheap import test)."""
    from process_improve.batch import features as feat_mod

    for short_name, long_name in {**_FEATURE_MAP, **_TIME_FEATURE_MAP}.items():
        assert hasattr(feat_mod, long_name), (
            f"Mapped feature '{short_name}' -> '{long_name}' but no such function exists."
        )


@pytest.mark.parametrize(
    "times",
    [[4.0, 0.0, 1.0, 2.0], ["2026-01-04T10:00", "2026-01-04T08:00", "2026-01-04T08:30", "2026-01-04T09:59"]],
    ids=["numbers", "dates"],
)
def test_last_and_area_read_the_rows_in_the_same_order(times: list) -> None:
    """The end point is the value at the latest time, wherever its row is; the slope and mean agree (REST-14)."""
    values = [40.0, 0.0, 10.0, 20.0]
    rows = [{"batch": "B", "time": t, "x": x} for t, x in zip(times, values, strict=True)]
    result = extract_batch_features(data=rows, value_columns=["x"], features=["last", "mean"], time_column="time")
    assert result["feature_matrix"][0]["x_endpoint"] == 40.0
    assert result["feature_matrix"][0]["x_mean"] == 17.5
    without = extract_batch_features(data=rows, value_columns=["x"], features=["last"])
    assert without["feature_matrix"][0]["x_endpoint"] == 20.0


def test_a_row_without_a_time_is_never_the_end_of_a_batch() -> None:
    rows = [{"batch": 1, "time": t, "x": x} for t, x in ((1.0, 5.0), (2.0, 6.0), (None, 7.0))]
    result = extract_batch_features(data=rows, value_columns=["x"], features=["last"], time_column="time")
    assert result["feature_matrix"][0]["x_endpoint"] == 6.0


def test_last_keeps_the_given_order_for_times_it_cannot_read() -> None:
    rows = [{"batch": 1, "t": t, "x": x} for t, x in (("09:00", 1.0), ("09:30", 2.0))]
    with pytest.warns(UserWarning, match="neither numbers nor ISO 8601 dates") as caught:
        result = extract_batch_features(data=rows, value_columns=["x"], features=["last"], time_column="t")
    assert result["feature_matrix"][0]["x_endpoint"] == 2.0
    assert caught[0].filename == __file__


def test_last_refuses_a_time_column_that_is_not_there() -> None:
    rows = [{"batch": 1, "t": t, "x": 1.0} for t in (0, 1)]
    result = extract_batch_features(data=rows, value_columns=["x"], features=["last"], time_column="tme")
    assert "'tme' is not a column" in result["error"]
