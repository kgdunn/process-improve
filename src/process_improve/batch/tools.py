"""(c) Kevin Dunn, 2010-2026. MIT License.

Agent-callable tool wrappers for batch process data analysis.

Pydantic input contract (ENG-04 / ENG-10): each tool pairs its
``@tool_spec`` decorator with a ``BaseModel`` carrying
``ConfigDict(extra="forbid")``; the function receives the parsed
model as its single positional argument.
"""

from __future__ import annotations

import warnings
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from process_improve._warnings import user_stacklevel
from process_improve.tool_spec import clean, get_tool_specs, tool_spec

_BATCH_TOOL_NAMES: list[str] = []


def _register(name: str) -> None:
    _BATCH_TOOL_NAMES.append(name)


# ---------------------------------------------------------------------------
# Feature name mapping
# ---------------------------------------------------------------------------

_FEATURE_MAP = {
    "mean": "f_mean",
    "median": "f_median",
    "std": "f_std",
    "iqr": "f_iqr",
    "sum": "f_sum",
    "min": "f_min",
    "max": "f_max",
    "last": "f_last",
    "count": "f_count",
}

_TIME_FEATURE_MAP = {
    "area": "f_area",
    "slope": "f_slope",
}


def _time_axis_kwargs(feature_name: str, time_column: str) -> dict[str, str]:
    """Name the time axis the way each time-dependent feature function spells it.

    ``f_area`` takes it as ``time_tag``. ``f_slope`` takes ``x_axis_tag``, and
    the same column as ``age_col``, which leaves it out of the tags when
    ``value_columns`` names it; passing ``time_tag`` to it raised a TypeError.
    """
    if feature_name == "slope":
        return {"x_axis_tag": time_column, "age_col": time_column}
    return {"time_tag": time_column}


def _in_time_order(df: pd.DataFrame, time_column: str) -> pd.DataFrame:
    """Return the rows in the order of their times: numbers, or ISO 8601 dates as text.

    A row without a time comes first, so that it is never taken for the end of a batch. Other times,
    such as 09:30, cannot be ordered: the rows stay as they were given, with a warning.
    """
    if time_column not in df:
        raise KeyError(f"time_column {time_column!r} is not a column of the data.")
    given = df[time_column]
    times = pd.to_numeric(given, errors="coerce")
    if times.notna().sum() < given.notna().sum():
        times = pd.to_datetime(given, errors="coerce", format="ISO8601", utc=True)
    if times.notna().sum() < given.notna().sum():
        warnings.warn(
            f"time_column {time_column!r} holds values that are neither numbers nor ISO 8601 dates, so 'last' is the "
            "last row of each batch in the order given.",
            UserWarning,
            stacklevel=user_stacklevel(),
        )
        return df
    in_order = times.reset_index(drop=True).sort_values(kind="stable", na_position="first").index
    return df.iloc[in_order]


# ---------------------------------------------------------------------------
# extract_batch_features
# ---------------------------------------------------------------------------


_BatchFeatureName = Literal[
    "mean",
    "median",
    "std",
    "iqr",
    "sum",
    "min",
    "max",
    "last",
    "count",
    "area",
    "slope",
]


class ExtractBatchFeaturesInput(BaseModel):
    """Input contract for ``extract_batch_features``."""

    model_config = ConfigDict(extra="forbid")

    data: list[dict[str, Any]] = Field(
        ...,
        min_length=2,
        description=(
            "Batch data as a list of row-dicts. Each dict must contain the batch_column "
            "and one or more value columns. Example: "
            "[{'batch': 'B1', 'time': 0, 'temp': 100}, {'batch': 'B1', 'time': 1, 'temp': 105}, ...]"
        ),
    )
    value_columns: list[str] = Field(
        ...,
        description="Column names of the measurement tags to extract features for.",
    )
    features: list[_BatchFeatureName] | None = Field(
        None,
        description="List of features to extract (default: ['mean', 'std']).",
    )
    batch_column: str = Field(
        "batch",
        description="Column name identifying each batch (default: 'batch').",
    )
    time_column: str | None = Field(
        None,
        description=(
            "Column name for the time/age axis. Required for 'area' and 'slope' features. 'last' takes the last row "
            "by this column; without it, give the rows of each batch in time order."
        ),
    )


@tool_spec(
    name="extract_batch_features",
    description=(
        "Extract summary features from batch process data. Given a table of time-series "
        "measurements from multiple batches, compute features like mean, std, slope, area, "
        "etc. for each batch and each measurement tag. "
        "The result is a feature matrix with one row per batch, suitable for multivariate "
        "analysis (e.g. PCA on batch data). "
        "Available features: 'mean', 'median', 'std', 'iqr', 'sum', "
        "'min', 'max', 'last', 'count'. "
        "Time-dependent features (require time_column): 'area', 'slope'. 'slope' is the robust "
        "repeated-median slope, not the least-squares slope. 'last' is the last measured value in "
        "time order when time_column is given, and in the order of the rows otherwise."
    ),
    input_model=ExtractBatchFeaturesInput,
    examples="""
    # "Extract mean and std for temperature and pressure from my batch data"
        -> ``extract_batch_features(
                data=[...],
                features=["mean", "std"],
                value_columns=["temperature", "pressure"],
                batch_column="batch_id"
            )``

    # "Get slope features for my reactor data"
        -> ``extract_batch_features(
                data=[...],
                features=["slope"],
                value_columns=["concentration"],
                batch_column="batch",
                time_column="time_minutes"
            )``
    """,
    category="batch",
)
def extract_batch_features(spec: ExtractBatchFeaturesInput) -> dict[str, Any]:
    """Extract summary features from batch process data."""
    from process_improve.batch import features as feat_mod  # noqa: PLC0415

    features = spec.features if spec.features is not None else ["mean", "std"]

    try:
        df = pd.DataFrame(spec.data)
        if "last" in features and spec.time_column is not None:
            df = _in_time_order(df, spec.time_column)

        results: list[pd.DataFrame] = []
        for feature_name in features:
            if feature_name in _FEATURE_MAP:
                func = getattr(feat_mod, _FEATURE_MAP[feature_name])
                result_df = func(df, tags=spec.value_columns, batch_col=spec.batch_column)
                results.append(result_df)
            elif feature_name in _TIME_FEATURE_MAP:
                if spec.time_column is None:
                    return {"error": f"Feature '{feature_name}' requires time_column to be specified."}
                func = getattr(feat_mod, _TIME_FEATURE_MAP[feature_name])
                result_df = func(
                    df,
                    **_time_axis_kwargs(feature_name, spec.time_column),
                    tags=spec.value_columns,
                    batch_col=spec.batch_column,
                )
                results.append(result_df)
            else:
                available = sorted(list(_FEATURE_MAP) + list(_TIME_FEATURE_MAP))
                return {"error": f"Unknown feature: '{feature_name}'. Available: {available}"}

        if results:
            combined = pd.concat(results, axis=1)
            feature_matrix = combined.reset_index().to_dict(orient="records")
            n_batches = len(combined)
            n_features = combined.shape[1]
        else:
            feature_matrix = []
            n_batches = 0
            n_features = 0

        return clean(
            {
                "feature_matrix": feature_matrix,
                "n_batches": n_batches,
                "n_features": n_features,
                "features_extracted": list(features),
            }
        )
    except (ValueError, TypeError, KeyError) as exc:
        return {"error": str(exc)}


_register("extract_batch_features")


# ---------------------------------------------------------------------------
# Module-level convenience
# ---------------------------------------------------------------------------


def get_batch_tool_specs() -> list[dict]:
    """Return tool specs for all batch tools registered in this module."""
    return get_tool_specs(names=_BATCH_TOOL_NAMES)
