# (c) Kevin Dunn, 2010-2026. MIT License.
"""Prediction intervals and confirmation-run testing (ENG-02).

When the response was transformed, the model, and so every prediction and interval,
is on the transformed scale. The results say so under ``scale``, and a confirmation
run is put on that scale with the same transform before it is compared.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from patsy import build_design_matrices
from scipy import stats
from statsmodels.regression.linear_model import RegressionResultsWrapper

from ._shared import as_settings, critical_value
from .transforms import to_model_scale, to_original_scale


def refuse_lost_points(kept: pd.Index, points: pd.DataFrame) -> None:
    """Refuse the new points the model has no value at: patsy leaves such a row out, and the rest would shift up.

    A setting may be missing there, or a term NaN, as ``np.log(x)`` is where ``x`` is below 0.
    """
    if len(kept) < len(points):
        lost = points.index.difference(kept).tolist()
        raise ValueError(
            f"The model has no value at {len(points) - len(kept)} of the new points, labelled {lost[:5]}: a setting "
            "is missing there, or a term is NaN, as np.log(x) is where x is below 0."
        )


def _kept_labels(ols_result: RegressionResultsWrapper, summary: pd.DataFrame, points: pd.DataFrame) -> pd.Index:
    """Find the labels of the new points the model has a value at.

    statsmodels before 0.15 numbers the summary's rows 0, 1, ..., so with a point left out they are not its labels:
    patsy's own design matrix keeps them. Only a formula drops a point, so only a formula model gets that far.
    """
    if len(summary) == len(points):
        return points.index
    data = ols_result.model.data
    design = data.model_spec if hasattr(data, "model_spec") else data.design_info  # design_info before 0.15
    return build_design_matrices([design], points, return_type="dataframe")[0].index


def _scale_label(transform_info: dict[str, Any] | None) -> str:
    """Describe the scale the model's predictions are on."""
    info = transform_info or {}
    transform = info.get("transform")
    if transform is None:
        return "response"
    if transform == "box_cox":
        shift = f", shift={info['box_cox_shift']:.4g}" if "box_cox_shift" in info else ""
        return f"box_cox(lambda={float(info['box_cox_lambda']):.4g}{shift}) of the response"
    if transform == "power":
        return f"power(p={info['power_exponent']:.4g}) of the response"
    if transform == "angular":
        return f"angular(n={info['angular_trials']}) of the response, in degrees"
    return f"{transform} of the response"


def _run_prediction(
    ols_result: RegressionResultsWrapper,
    new_points: pd.DataFrame,
    alpha: float = 0.05,
    transform_info: dict[str, Any] | None = None,
    weights: pd.Series | None = None,
) -> dict[str, Any]:
    """Predictions with confidence and prediction intervals, on the scale the model was fitted on.

    With a transformed response each record also holds ``response_units``: the prediction put back in
    the response's own units (its ``median``) and the intervals' ends put back, low before high. In a
    weighted fit a new point's prediction interval is for a run of its ``weights``, 1 without them.
    """
    summary = ols_result.get_prediction(new_points, weights=weights).summary_frame(alpha=alpha)
    refuse_lost_points(_kept_labels(ols_result, summary, new_points), new_points)

    records: list[dict[str, Any]] = [
        {
            "predicted": float(row["mean"]),
            "ci_low": float(row["mean_ci_lower"]),
            "ci_high": float(row["mean_ci_upper"]),
            "pi_low": float(row["obs_ci_lower"]),
            "pi_high": float(row["obs_ci_upper"]),
        }
        for _i, row in summary.iterrows()
    ]
    if (transform_info or {}).get("transform") is not None:
        for record in records:
            record["response_units"] = _in_response_units(record, transform_info or {})
    return {"predictions": records, "prediction_scale": _scale_label(transform_info)}


def _in_response_units(record: dict[str, float], info: dict[str, Any]) -> dict[str, float | None]:
    """Put a prediction and its intervals back in the response's units; an unbounded end is ``None``."""
    out: dict[str, float | None] = {"median": float(to_original_scale(record["predicted"], info))}
    for low, high in (("ci_low", "ci_high"), ("pi_low", "pi_high")):
        ends = sorted(float(v) for v in to_original_scale([record[low], record[high]], info))
        if info["transform"] == "inverse" and record[low] < 0 < record[high]:
            # 1/y passes through 0, so y is unbounded: keep the side of the interval the prediction is on
            ends = [1.0 / record[high], math.inf] if record["predicted"] > 0 else [-math.inf, 1.0 / record[low]]
        out[low], out[high] = (v if math.isfinite(v) else None for v in ends)
    return out


def _groups_of_settings(new_points: pd.DataFrame, runs: pd.DataFrame) -> list[list[int]]:
    """Return the positions of the new points grouped by equal settings, in order of first appearance.

    They are equal to rounding, as those of replicates are (:func:`~._shared.as_settings`), beside the range each
    factor has in ``runs`` and the new points together.
    """
    groups: dict[tuple[Any, ...], list[int]] = {}
    for i, row in enumerate(as_settings(new_points, runs).itertuples(index=False, name=None)):
        key = tuple(None if pd.isna(v) else v for v in row)  # a point that names no block has a missing value there
        groups.setdefault(key, []).append(i)
    return list(groups.values())


def mean_half_width(ols_result: RegressionResultsWrapper, mean_se: float, n_runs: float, alpha: float) -> float:
    """Return the half-width of the prediction interval for the mean of ``n_runs`` new runs at one setting.

    It is ``q sqrt(mean_se**2 + s**2 / n_runs)``, with ``mean_se`` the standard error of the fitted mean
    there, ``s**2`` the error variance of the fit and ``q`` its critical value
    (:func:`~._shared.critical_value`). An interval announced before the runs are made and the one they
    are judged against are both worked here, so they are the same interval.
    """
    return critical_value(ols_result, alpha) * float(np.sqrt(mean_se**2 + ols_result.scale / n_runs))


#: The fewest blocks whose spread sets an interval for a run in another one. Two give it one degree of freedom, and a
#: 95% interval 12.7 times that spread each way, which nearly any run falls in: "confirmed" would then say nothing.
_FEWEST_BLOCKS = 3


@dataclass(frozen=True)
class NewBlock:
    """The new runs that are in no block of the study, and what the study says of the shift of theirs.

    The runs of the study differ from block to block by the fitted shifts. Those scatter by the variance between
    blocks and by the error of each shift, ``error_factor`` times the error variance on average, so their variance
    ``spread`` estimates the sum of the two on ``blocks - 1`` degrees of freedom. ``problem`` says why there is no
    such estimate, when there is none.
    """

    rows: np.ndarray  # whether each new run is one of them
    blocks: int
    spread: float = math.nan
    error_factor: float = math.nan
    problem: str | None = None

    def half_width(self, ols_result: RegressionResultsWrapper, mean_se: float, n_runs: float, alpha: float) -> float:
        """Return the half-width of the interval for the mean of ``n_runs`` runs at one setting, made in one new block.

        That mean less the prediction for the average block has the variance ``(1 + 1/b) s_b^2`` of a new shift
        beside the average of ``b``, plus the errors of the runs and of the fit. ``(1 + 1/b) spread`` holds the
        first and part of the second; what is left is ``k s^2``. The two estimates are independent, and
        ``sqrt(t_1^2 (1 + 1/b) spread + t_2^2 k s^2)``, each with the t of its own degrees of freedom, covers at
        least the level stated whatever the two variances are (Banerjee, 1961), for blocks balanced over the factors.
        In simulations of very uneven blocks it left out up to 5.7% at 5%. An interval on Satterthwaite's
        degrees of freedom does not: with the REML variances too, three blocks left out up to 9% at 5%.
        """
        if self.problem:
            return math.nan
        between = 1 + 1 / self.blocks
        # Below 0 for a mean of many runs, or where the blocks are not balanced over the factors.
        within = max(mean_se**2 + ols_result.scale * (1 / n_runs - between * self.error_factor), 0.0)
        t_between = float(stats.t.isf(alpha / 2, self.blocks - 1))
        return float(np.sqrt(t_between**2 * between * self.spread + critical_value(ols_result, alpha) ** 2 * within))


def new_block(
    ols_result: RegressionResultsWrapper, rows: np.ndarray, contrasts: np.ndarray, names: Sequence[str]
) -> NewBlock:
    """Read the variation between blocks off the fit, for the new runs ``rows`` that name no block.

    ``contrasts`` holds each block's row in the columns ``names``, the block contrasts of the model.
    """
    n_blocks = len(contrasts)
    columns = [str(name) for name in ols_result.model.exog_names]
    what = "The new runs name no block of the study, so they are taken to be made in a new block, which has a shift of "
    if any(":" in column and set(column.split(":")) & set(names) for column in columns):
        return NewBlock(
            rows,
            n_blocks,
            problem=what
            + "its own. In this model the effects of the factors differ from block to block too, and those "
            "of a new block are not known, so the runs are not judged.",
        )
    if n_blocks < _FEWEST_BLOCKS:
        return NewBlock(
            rows,
            n_blocks,
            problem=what + f"its own. The study has {n_blocks} blocks, too few to say how much blocks differ, so the "
            "runs are not judged. If they were made in a block of the study, name it in their Block column; else make "
            "the comparison again with three blocks or more.",
        )
    shifts = np.zeros((n_blocks, len(columns)))
    shifts[:, [columns.index(name) for name in names]] = contrasts
    unscaled = np.asarray(ols_result.normalized_cov_params, dtype=float)
    exog = np.asarray(ols_result.model.wexog, dtype=float)
    if not np.allclose(shifts @ unscaled @ (exog.T @ exog), shifts, atol=1e-6):
        return NewBlock(
            rows,
            n_blocks,
            problem=what + "its own. A term of the model is aliased with the blocks of the study, so the runs do not "
            "say how much blocks differ, and the new runs are not judged.",
        )
    estimated = shifts @ np.asarray(ols_result.params, dtype=float)
    return NewBlock(
        rows,
        n_blocks,
        spread=float(np.sum(estimated**2) / (n_blocks - 1)),  # the shifts sum to zero
        error_factor=float(np.trace(shifts @ unscaled @ shifts.T) / (n_blocks - 1)),
    )


def _mean_tests(
    ols_result: RegressionResultsWrapper,
    new_points: pd.DataFrame,
    summary: pd.DataFrame,
    observed: tuple[np.ndarray, np.ndarray],
    alpha: float,
    weights: pd.Series | None = None,
    unnamed: NewBlock | None = None,
) -> list[dict[str, Any]]:
    """Test the mean of the runs at each distinct setting against the prediction interval for such a mean.

    The interval for the mean of ``m`` new runs at a point is
    ``predicted +/- q sqrt(se_fit**2 + s**2 / m)``, with ``se_fit`` the standard error of the
    fitted mean there, ``s**2`` the error variance (the residual mean square, or the ``error``
    or ``sigma`` given in its place) and ``q`` the critical value that the interval for one run
    has too (:func:`mean_half_width`). ``observed`` holds the runs on the response's
    own scale and on the model's. With ``weights`` the runs' mean is weighted and ``m`` is the
    sum of their weights. The runs of ``unnamed`` are in a new block (:class:`NewBlock`).
    """
    raw, on_scale = observed
    counts = np.ones(len(new_points)) if weights is None else np.asarray(weights, dtype=float)
    settings = new_points if weights is None else new_points.drop(columns=weights.name)
    tests = []
    for members in _groups_of_settings(settings, ols_result.model.data.frame):
        first = summary.iloc[members[0]]
        predicted = float(first["mean"])
        inputs = float(first["mean_se"]), float(counts[members].sum()), alpha
        if unnamed is not None and unnamed.rows[members[0]]:
            half = unnamed.half_width(ols_result, *inputs)
        else:
            half = mean_half_width(ols_result, *inputs)
        observed_mean = float(np.average(on_scale[members], weights=counts[members]))
        record: dict[str, Any] = {
            "settings": settings.iloc[members[0]].to_dict(),
            "n_runs": len(members),
            "observed_mean": float(np.average(raw[members], weights=counts[members])),
            "predicted": predicted,
            "pi_low": predicted - half,
            "pi_high": predicted + half,
            "within_PI": bool(abs(observed_mean - predicted) <= half) if np.isfinite(half) else None,
        }
        if on_scale is not raw:
            record["observed_mean_transformed"] = observed_mean
        tests.append(record)
    return tests


_IN_A_NEW_BLOCK = (
    "The new runs that name no block of the study are taken to be made in one new block, which shifts them all alike: "
    "their intervals hold the variation between the blocks of the study as well as that between runs. If they were "
    "made in a block of the study, name it in their Block column for a narrower interval."
)


def _run_confirmation_test(
    ols_result: RegressionResultsWrapper,
    new_points: pd.DataFrame,
    observed: list[float],
    alpha: float = 0.05,
    transform_info: dict[str, Any] | None = None,
    weights: pd.Series | None = None,
    unnamed: NewBlock | None = None,
) -> dict[str, Any]:
    """Compare observed confirmation runs with the model's prediction intervals.

    ``observed`` is on the response's own scale; with a transformed response it is
    transformed the same way before the comparison, and both are reported.

    Each run is compared with the prediction interval for one new run (``results``,
    ``all_within_PI``). The verdict, ``confirmed``, instead compares the mean of the runs
    at each distinct setting with the prediction interval for the mean of that many runs
    (``mean_tests``). Requiring every run to fall inside its own 95% interval fails a
    correct model about one time in seven with three runs (``1 - 0.95**3``, a little
    less as the runs share the fitted mean), and more often with more runs; the test of
    the mean keeps the stated 5% false alarm per setting. ``confirmed`` and ``all_within_PI``
    are None when the fit has no error variance (no residual degrees of freedom, and neither
    a ``sigma`` nor an ``error`` given), so no interval exists. In a weighted fit each
    run's interval is for a run of its ``weights``, 1 without them.

    In a model with blocks, the new runs that name none, ``unnamed``, are taken to be made in a block of
    their own: their intervals hold the variation between blocks as well, read from the fitted shifts
    (:class:`NewBlock`). A correct model with a standard deviation between blocks of twice that of a
    run failed to confirm half the time without it (#1969). Where the study cannot give it, there is no
    verdict; the ``note`` says which.
    """
    observed_raw = np.asarray(observed, dtype=float).reshape(-1)
    if len(observed_raw) != len(new_points):
        raise ValueError(
            f"observed_at_new has {len(observed_raw)} values but new_points has {len(new_points)} rows; "
            "give one observation per new point."
        )
    observed_model = to_model_scale(observed_raw, transform_info or {}, what="observed_at_new")
    summary = ols_result.get_prediction(new_points, weights=weights).summary_frame(alpha=alpha)
    refuse_lost_points(_kept_labels(ols_result, summary, new_points), new_points)
    transformed = (transform_info or {}).get("transform") is not None

    results = []
    for i, obs in enumerate(observed_raw):
        row = summary.iloc[i]
        pi_low, pi_high = float(row["obs_ci_lower"]), float(row["obs_ci_upper"])
        if unnamed is not None and unnamed.rows[i]:
            weight = 1.0 if weights is None else float(weights.iloc[i])
            half = unnamed.half_width(ols_result, float(row["mean_se"]), weight, alpha)
            pi_low, pi_high = float(row["mean"]) - half, float(row["mean"]) + half
        on_scale = float(observed_model[i])
        record: dict[str, Any] = {
            "observed": float(obs),
            "predicted": float(row["mean"]),
            "pi_low": pi_low,
            "pi_high": pi_high,
            "within_PI": bool(pi_low <= on_scale <= pi_high) if np.isfinite(pi_high - pi_low) else None,
        }
        if transformed:
            record["observed_transformed"] = on_scale
        results.append(record)

    mean_tests = _mean_tests(
        ols_result,
        new_points,
        summary,
        (observed_raw, observed_model if transformed else observed_raw),
        alpha,
        weights,
        unnamed,
    )
    verdicts = [test["within_PI"] for test in mean_tests]
    each = [result["within_PI"] for result in results]
    return {
        "confirmation_test": {
            "confirmed": None if None in verdicts else all(verdicts),
            "mean_tests": mean_tests,
            "results": results,
            "all_within_PI": None if None in each else all(each),
            "confidence_level": 1.0 - alpha,
            "scale": _scale_label(transform_info),
        }
        | ({"note": unnamed.problem or _IN_A_NEW_BLOCK} if unnamed is not None else {})
    }
