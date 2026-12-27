import pathlib

import numpy as np
import pandas as pd
import pytest

from process_improve.batch.data_input import (
    dict_to_melted,
    dict_to_wide,
    melt_df_to_series,
    melted_to_dict,
    melted_to_wide,
    wide_to_dict,
    wide_to_melted,
)


@pytest.fixture
def aligned_batch_dict() -> dict:
    """Two batches with identical shape, suitable for dict/wide conversions."""
    return {
        "A": pd.DataFrame({"temp": [1.0, 2.0, 3.0], "press": [4.0, 5.0, 6.0]}),
        "B": pd.DataFrame({"temp": [7.0, 8.0, 9.0], "press": [10.0, 11.0, 12.0]}),
    }


@pytest.fixture
def nylon_raw_melteddata() -> pd.DataFrame:
    """Load raw nylon melted data."""
    return pd.read_csv(
        pathlib.Path(__file__).parents[2] / "src" / "process_improve" / "datasets" / "batch" / "nylon.csv"
    )


def test_melted_to_dict(nylon_raw_melteddata: pd.DataFrame) -> None:
    """Test conversion from melted format to dictionary."""
    out = melted_to_dict(nylon_raw_melteddata, batch_id_col="batch_id")
    assert len(out) == 57


def test_melted_to_wide(aligned_batch_dict: dict) -> None:
    """melted_to_wide matches the dict_to_wide(melted_to_dict(...)) composition."""
    melted = dict_to_melted(aligned_batch_dict)
    out = melted_to_wide(melted, batch_id_col="batch_id")
    expected = dict_to_wide(aligned_batch_dict)
    pd.testing.assert_frame_equal(out, expected)
    assert list(out.columns.names) == ["tag", "sequence"]


def test_melted_to_wide_missing_batch_id_column() -> None:
    """A missing batch-identifier column raises a clear error."""
    with pytest.raises(ValueError, match="does not exist"):
        melted_to_wide(pd.DataFrame({"x": [1, 2]}), batch_id_col="batch_id")


def test_wide_to_dict_round_trip(aligned_batch_dict: dict) -> None:
    """wide_to_dict inverts dict_to_wide."""
    out = wide_to_dict(dict_to_wide(aligned_batch_dict))
    assert set(out.keys()) == set(aligned_batch_dict.keys())
    for batch_id, original in aligned_batch_dict.items():
        recovered = out[batch_id]
        pd.testing.assert_frame_equal(recovered.sort_index(axis=1), original.sort_index(axis=1), check_index_type=False)


def test_wide_to_dict_group_by_batch_round_trip(aligned_batch_dict: dict) -> None:
    """wide_to_dict also inverts the group_by_batch=True column ordering."""
    out = wide_to_dict(dict_to_wide(aligned_batch_dict, group_by_batch=True))
    for batch_id, original in aligned_batch_dict.items():
        pd.testing.assert_frame_equal(
            out[batch_id].sort_index(axis=1), original.sort_index(axis=1), check_index_type=False
        )


def test_wide_to_dict_rejects_flat_columns() -> None:
    """A frame without the 2-level (tag, sequence) column index is rejected."""
    with pytest.raises(ValueError, match="2-level column index"):
        wide_to_dict(pd.DataFrame({"x": [1, 2]}))


def test_wide_to_melted_round_trip(aligned_batch_dict: dict) -> None:
    """wide_to_melted recovers a melted frame equivalent to dict_to_melted's."""
    out = wide_to_melted(dict_to_wide(aligned_batch_dict))
    expected = dict_to_melted(aligned_batch_dict)
    assert "batch_id" in out.columns
    assert out.shape[0] == expected.shape[0]
    for batch_id in aligned_batch_dict:
        recovered = out[out["batch_id"] == batch_id].drop(columns="batch_id").reset_index(drop=True)
        original = expected[expected["batch_id"] == batch_id].drop(columns="batch_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(recovered.sort_index(axis=1), original.sort_index(axis=1), check_index_type=False)


def test_melted_to_wide_on_real_data(nylon_raw_melteddata: pd.DataFrame) -> None:
    """Wide conversion of (truncation-aligned) nylon data has one row per batch."""
    # The bundled nylon batches differ slightly in duration; truncate to the
    # shortest so the wide format is meaningful.
    batches = melted_to_dict(nylon_raw_melteddata, batch_id_col="batch_id")
    shortest = min(batch.shape[0] for batch in batches.values())
    truncated = {k: v.iloc[:shortest].reset_index(drop=True) for k, v in batches.items()}
    wide = dict_to_wide({k: v.drop(columns="batch_id") for k, v in truncated.items()})
    assert wide.shape == (57, 10 * shortest)
    recovered = wide_to_dict(wide)
    assert len(recovered) == 57


def test_dict_to_melted_default_inserts_batch_id(aligned_batch_dict: dict) -> None:
    """With defaults, a batch_id column is added and no sequence column."""
    out = dict_to_melted(aligned_batch_dict)
    assert "batch_id" in out.columns
    assert "_sequence_" not in out.columns
    assert out.shape[0] == 6


def test_dict_to_melted_without_batch_id_column(aligned_batch_dict: dict) -> None:
    """When insert_batch_id_column is False, no batch_id column is added."""
    out = dict_to_melted(aligned_batch_dict, insert_batch_id_column=False)
    assert "batch_id" not in out.columns
    assert out.shape[0] == 6


def test_dict_to_wide_group_by_batch(aligned_batch_dict: dict) -> None:
    """dict_to_wide accepts the group_by_batch flag."""
    out = dict_to_wide(aligned_batch_dict, group_by_batch=True)
    assert out.shape[0] == 2


def test_dict_to_wide_column_index_levels(aligned_batch_dict: dict) -> None:
    """The wide output has a named 2-level (tag, sequence) column index."""
    out = dict_to_wide(aligned_batch_dict)
    assert list(out.columns.names) == ["tag", "sequence"]
    assert out.shape == (2, 6)
    # default: tag-major ordering, so the outer level is the tag
    assert out.columns[0][0] == "press"


def test_dict_to_wide_group_by_batch_reorders_columns(aligned_batch_dict: dict) -> None:
    """group_by_batch swaps the column levels so sequence is the outer level."""
    out = dict_to_wide(aligned_batch_dict, group_by_batch=True)
    assert list(out.columns.names) == ["sequence", "tag"]
    # sequence-major ordering: the first two columns are both sequence 0
    assert out.columns[0][0] == 0
    assert out.columns[1][0] == 0


def test_melt_df_to_series() -> None:
    """Test melting a DataFrame to a Series."""
    df = pd.DataFrame({"batch_id": ["A", "A"], "temp": [1.0, 2.0], "press": [3.0, 4.0]})
    series = melt_df_to_series(df, name="obs")
    assert isinstance(series, pd.Series)
    assert series.name == "obs"
    assert len(series) == 4


def test_melt_df_to_series_with_explicit_exclusions() -> None:
    """Columns named in exclude_columns are left out of the melted series, replacing the batch_id default."""
    df = pd.DataFrame({"batch_id": ["A", "A"], "temp": [1.0, 2.0], "press": [3.0, 4.0]})
    series = melt_df_to_series(df, exclude_columns=["batch_id", "press"])
    assert series.to_dict() == {("temp", 0): 1.0, ("temp", 1): 2.0}


def test_dict_to_melted_reverses_melted_to_dict_for_batches_of_unequal_length() -> None:
    """Batches of 4, 2 and 3 samples come back as the frame they were split from (BAT-24)."""
    melted = pd.DataFrame({"batch_id": list("AAAABBCCC"), "temp": np.arange(9.0), "press": np.arange(9.0) ** 2})
    split = melted_to_dict(melted, "batch_id")
    pd.testing.assert_frame_equal(dict_to_melted(split), melted)
    without = {name: frame.drop(columns="batch_id") for name, frame in split.items()}
    pd.testing.assert_frame_equal(dict_to_melted(without), melted, check_dtype=False)
    numbered = dict_to_melted(split, insert_sequence_column=True)
    assert numbered["_sequence_"].tolist() == [0, 1, 2, 3, 0, 1, 0, 1, 2]


def test_dict_to_wide_refuses_batches_of_unequal_length() -> None:
    batches = {"A": pd.DataFrame({"x": [1.0, 2.0, 3.0]}), "B": pd.DataFrame({"x": [1.0, 2.0]})}
    with pytest.raises(ValueError, match=r"same number of samples .* shortest has 2 and the longest 3\."):
        dict_to_wide(batches)


def test_dict_to_wide_refuses_two_batches_of_one_name() -> None:
    """They were averaged into one row, [2, 3] here, without a word (BAT-08)."""
    batches = {key: pd.DataFrame({"batch_id": 1, "x": x}) for key, x in (("A", [1.0, 2.0]), ("B", [3.0, 4.0]))}
    with pytest.raises(ValueError, match="Batches A and B have the same name, 1, from their `batch_id` column"):
        dict_to_wide(batches)


def test_a_batch_id_column_without_a_value_leaves_the_key_as_the_name() -> None:
    batches = {key: pd.DataFrame({"batch_id": np.nan, "x": [key, key + 1.0]}) for key in (1, 2)}
    wide = dict_to_wide(batches)
    assert list(wide.index) == [1, 2]
    assert wide.to_numpy().tolist() == [[1.0, 2.0], [2.0, 3.0]]


def test_dict_to_wide_refuses_a_frame_that_holds_two_batches() -> None:
    batches = {"A": pd.DataFrame({"batch_id": [1, 1, 2, 2], "x": [1.0, 2.0, 3.0, 4.0]})}
    with pytest.raises(ValueError, match=r"column of batch A names more than one batch: \[1, 2\]"):
        dict_to_wide(batches)


@pytest.mark.parametrize("group_by_batch", [False, True])
def test_dict_to_wide_keeps_a_cell_missing_in_every_batch(group_by_batch: bool) -> None:
    """Three batches of two tags and three samples unfold to six columns, all of them (BAT-08)."""
    batches = {i: pd.DataFrame({"zeta": [i, np.nan, 3.0], "alpha": [4.0, 5.0, 6.0 + i]}, dtype=float) for i in range(3)}
    batches[3] = pd.DataFrame({"zeta": [np.nan] * 3, "alpha": [np.nan] * 3})
    wide = dict_to_wide(batches, group_by_batch=group_by_batch)
    assert wide.shape == (4, 6)
    tags = wide.columns.get_level_values("tag")
    # Tags in alphabetical order, samples in time order.
    zeta = wide.loc[:, tags == "zeta"].to_numpy()
    alpha = wide.loc[:, tags == "alpha"].to_numpy()
    nan = np.nan
    np.testing.assert_array_equal(zeta, [[0, nan, 3], [1, nan, 3], [2, nan, 3], [nan] * 3])
    np.testing.assert_array_equal(alpha, [[4, 5, 6], [4, 5, 7], [4, 5, 8], [nan] * 3])
    if not group_by_batch:
        assert list(dict.fromkeys(tags)) == ["alpha", "zeta"]
