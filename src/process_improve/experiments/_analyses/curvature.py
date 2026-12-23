# (c) Kevin Dunn, 2010-2026. MIT License.
"""Curvature test: center-point mean against factorial-point mean (ENG-02).

The single-degree-of-freedom test of Montgomery (*Design and Analysis of
Experiments*, section 6.8): ``SS_curvature = nF nC (yF - yC)**2 / (nF + nC)`` on one
degree of freedom, tested against **pure error** from the replicated runs (the center
points, and any other replicated settings). The residual of a model fitted to every
run cannot serve as the denominator: it holds the curvature contrast itself, so the
two are not independent, and real curvature inflates the very error it is judged by.

The contrast is the coefficient of a column that marks the center runs, in the first-order
model of the two-level and the center runs with their blocks and labels. The other runs, the
axial ones among them, are left out: they hold curvature of their own. When every block holds
the two kinds of run in the same proportion, and the two-level runs are balanced, that is
``yC - yF`` and the formula above. When the blocks do not, the difference of the two means holds
a part of the shift between the blocks (#1969).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from scipy import stats

from process_improve._linalg import is_negligible

from .diagnostics import _orthonormal
from .lack_of_fit import pure_error


def _run_curvature_test(
    design_df: pd.DataFrame,
    response_col: str,
    factor_cols: list[str],
    alpha: float = 0.05,
    group_cols: list[str] | None = None,
    coded_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Test for curvature by comparing the center-point and factorial-point means against pure error.

    Parameters
    ----------
    design_df : pandas.DataFrame
        Factor settings and the response, in coded units.
    response_col : str
        Name of the response column.
    factor_cols : list[str]
        Factor column names. Center points have every numeric factor at 0, factorial points
        every numeric factor at -1 or +1; a factor of labels has neither, and the two kinds of
        run are compared at the same labels.
    alpha : float
        Significance level for the ``significant`` flag.
    group_cols : list[str] or None
        Columns that identify replicated runs for pure error; ``factor_cols`` when
        ``None`` (pass the block column too when the design is blocked). A column here that is
        not a factor is a block, and the two kinds of run are compared within it.
    coded_df : pandas.DataFrame or None
        The same runs on a coded scale, where the center and two-level runs are looked for when
        ``design_df`` has none, as when its factors are in their own units.

    Returns
    -------
    dict[str, Any]
        ``{"curvature_test": {...}}`` with the two means; the ``difference`` between them
        (factorial less center, ``yF - yC``, as Box, Hunter and Hunter and Montgomery write it: it
        estimates the sum of the pure quadratic coefficients, b11 + ... + bkk), adjusted for the
        blocks, the labels and the first-order terms, with a ``note`` when that changes it; its
        ``std_error``, which is ``s * sqrt(1/nF + 1/nC)`` without adjustment, with ``s`` from pure
        error; the F statistic (and the equivalent t statistic, ``difference / std_error``) on
        ``(1, df_pure_error)`` degrees of freedom, the p-value and the ``significant`` flag. Or an
        ``error``, as when no block holds both kinds of run, so that nothing tells curvature from
        the shift between the blocks.
    """
    y = design_df[response_col].to_numpy(dtype=float)
    labels = [c for c in factor_cols if not is_numeric_dtype(design_df[c]) or is_bool_dtype(design_df[c])]
    numeric = [c for c in factor_cols if c not in labels]
    settings = design_df[numeric]
    is_center, is_factorial = _center_and_two_level(settings)
    if coded_df is not None and not (is_center.any() and is_factorial.any()):
        settings = coded_df[numeric]
        is_center, is_factorial = _center_and_two_level(settings)
    n_center = int(is_center.sum())
    if n_center == 0:
        return {"curvature_test": {"error": "No center points in design."}}

    n_factorial = int(is_factorial.sum())
    if n_factorial == 0:
        return {"curvature_test": {"error": "No factorial points found."}}

    blocks = [c for c in group_cols or [] if c not in factor_cols]
    used = is_center | is_factorial
    levels = [pd.get_dummies(design_df.loc[used, c].astype(str)).to_numpy(dtype=float) for c in [*labels, *blocks]]
    others = _orthonormal(np.hstack([np.ones((used.sum(), 1)), settings[used].to_numpy(dtype=float), *levels]))
    marks = is_center[used].astype(float)
    own = marks - others @ (others.T @ marks)  # what marks the center runs that no other term reproduces
    if is_negligible(np.linalg.norm(own), np.linalg.norm(marks)):
        return {"curvature_test": {"error": _inseparable(design_df[blocks], is_center, is_factorial)}}

    ss_pe, df_pe = pure_error(design_df, response_col, group_cols or factor_cols)
    if df_pe == 0 or ss_pe <= 0:
        return {
            "curvature_test": {
                "error": "No pure error: the test needs replicated runs, such as two or more center points."
            }
        }
    ms_pe = ss_pe / df_pe

    information = float(own @ own)  # nF nC / (nF + nC) in a balanced design
    y_center_mean = float(y[is_center].mean())
    y_factorial_mean = float(y[is_factorial].mean())
    difference = -float(own @ y[used]) / information
    std_error = (ms_pe / information) ** 0.5
    ss_curvature = information * difference**2
    f_stat = ss_curvature / ms_pe
    p_value = float(stats.f.sf(f_stat, 1, df_pe))
    as_the_means = is_negligible(difference - (y_factorial_mean - y_center_mean), y[used] - y[used].mean())

    return {
        "curvature_test": {
            "center_point_mean": y_center_mean,
            "factorial_point_mean": y_factorial_mean,
            "difference": difference,
            "std_error": float(std_error),
            "ss_curvature": float(ss_curvature),
            "ms_pure_error": float(ms_pe),
            "df_pure_error": int(df_pe),
            "F_statistic": float(f_stat),
            "t_statistic": float(difference / std_error),
            "p_value": p_value,
            "significant": p_value < alpha,
            "significance_level": alpha,
            "n_center_points": n_center,
            "n_factorial_points": n_factorial,
            **({} if as_the_means else {"note": _ADJUSTED_NOTE}),
        }
    }


_ADJUSTED_NOTE = (
    "The difference is adjusted for the shifts between the blocks, the labels and the factors' own effects, which the "
    "center and the factorial runs do not hold in the same proportion, so it is not the difference of the two means."
)


def _inseparable(blocks: pd.DataFrame, is_center: np.ndarray, is_factorial: np.ndarray) -> str:
    """Say why nothing tells the curvature from the other terms: the blocks, or too few settings run."""
    if not blocks.empty:
        block = blocks.astype(str).agg("/".join, axis=1)
        if not set(block[is_center]) & set(block[is_factorial]):
            return (
                "No block holds both center points and factorial points, so their difference holds that of the "
                "blocks as well, and curvature cannot be tested. Run center points in a block with factorial points."
            )
    return (
        "These runs cannot tell curvature from the effects of the factors and the blocks: the factorial points are "
        "too few, or never at the same labels as the center points."
    )


def _center_and_two_level(settings: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Mark the runs with every numeric factor at 0, and those with every one at -1 or +1, to rounding.

    Without a numeric factor there are neither.
    """
    values = settings.to_numpy(dtype=float)
    if values.shape[1] == 0:
        return np.zeros(len(values), dtype=bool), np.zeros(len(values), dtype=bool)
    is_center = np.isclose(values, 0.0, rtol=0.0, atol=1e-9).all(axis=1)
    return is_center, np.isclose(np.abs(values), 1.0, rtol=0.0, atol=1e-9).all(axis=1)
