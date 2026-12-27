"""Residual diagnostic plots and Box-Cox transformation plot.

The diagnostic plots assess model adequacy:

- Actual by predicted: the first look at a fit (the points should lie along the line)
- Residuals vs fitted: check for patterns (should be random scatter)
- Normal probability: check normality of residuals
- Residuals vs order: check for time-dependent patterns
- Box-Cox: find the optimal power transformation

All but the last consume the ``residual_diagnostics`` key from
:func:`~process_improve.experiments.analysis.analyze_experiment`; the Box-Cox plot fits the
analysis's model again to the runs, at each power. With ``studentized=True`` the
two residual plots draw each run's externally studentized residual, with limits (see
:func:`_studentized`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from patsy import dmatrix
from scipy import stats

from process_improve.experiments._analyses._shared import _LEVERAGE_OF_ONE
from process_improve.experiments._analyses.box_cox import _profile
from process_improve.experiments._analyses.diagnostics import run_order_positions
from process_improve.experiments._analyses.split_plot import sum_coding_env
from process_improve.experiments._analyses.transforms import to_model_scale, transform_label
from process_improve.experiments._formula import stand_ins_for, with_stand_ins
from process_improve.experiments.analysis import (
    _add_block_term,
    _references,
    _refuse_weights,
    _safe_formula_data,
)
from process_improve.experiments.effect_estimates import _plotting_positions
from process_improve.experiments.visualization.plots.registry import BasePlot, register_plot
from process_improve.experiments.visualization.plots.surfaces import _own_runs
from process_improve.visualization.colors import DIAGNOSTIC_COLORS, DOE_PALETTE
from process_improve.visualization.spec import (
    Annotation,
    ChartSpec,
    Encoding,
    LayerSpec,
    PanelSpec,
)
from process_improve.visualization.types import AnnotationType, MarkType

if TYPE_CHECKING:
    from collections.abc import Sequence

# ---------------------------------------------------------------------------
# Studentized residuals and their limits
# ---------------------------------------------------------------------------


def _studentized(plot: BasePlot) -> tuple[np.ndarray, dict[str, float]] | None:
    """Return each run's externally studentized residual and the limits to judge them by, or None without them.

    A run's externally studentized residual is its residual over its own standard error, with the
    error standard deviation taken from the fit without that run. Under the model, with normal
    errors, it follows a t distribution exactly, on one degree of freedom fewer than the fit's
    residual. Two limits follow, at ``alpha = 1 - confidence_level``:

    - ``individual``, the ``1 - alpha/2`` quantile: a run named before the data were seen is beyond
      it with probability alpha;
    - ``simultaneous``, the ``1 - alpha/(2n)`` quantile for the ``n`` runs drawn (Bonferroni's
      limit): one run or more is beyond it with probability alpha at most.

    A fixed limit such as 3 has neither property: on 3 degrees of freedom a run is beyond 3 with
    probability 0.058. The internally studentized residual is no better served by one: it cannot
    be larger than the square root of the residual degrees of freedom.

    None when the fit has fewer than two residual degrees of freedom, so that none is left once a
    run is taken out, or when ``analysis_results`` does not hold the residuals and the
    ``model_summary`` with its ``df_residual``. A run with a leverage of 1 is fitted exactly
    whatever its response, so it has no studentized residual: it is ``nan`` and is not counted in
    ``n``.
    """
    diagnostics = plot._get_residual_diagnostics()
    found = diagnostics.get("externally_studentized_residuals") or []
    values = np.array([np.nan if value is None else value for value in found], dtype=float)
    # The residual of a run with a leverage of 1 is 0 over 0, which rounding can turn into any number.
    leverage = np.array(diagnostics.get("leverage") or [0.0] * len(values), dtype=float)
    values[1 - leverage < _LEVERAGE_OF_ONE] = np.nan
    df_residual = (plot.analysis_results.get("model_summary") or {}).get("df_residual")
    n = int(np.isfinite(values).sum())
    if df_residual is None or df_residual < 2 or n == 0:
        return None
    alpha, df = 1 - plot.confidence_level, float(df_residual) - 1
    return values, {
        "degrees_of_freedom": df,
        "individual": float(stats.t.isf(alpha / 2, df)),
        "simultaneous": float(stats.t.isf(alpha / (2 * n), df)),
    }


_NOT_STUDENTIZED = "needs a fit with two or more residual degrees of freedom"
_FITTED_EXACTLY = "the model fits every run exactly"


def _studentized_chart(
    plot: BasePlot,
    x: Sequence[float],
    *,
    x_field: str,
    x_title: str,
    title: str,
    plot_type: str,
    connect: bool = False,
) -> ChartSpec:
    """Return the chart of each run's externally studentized residual against ``x``, with the two limits.

    The individual limits are dashed and the simultaneous ones solid. A run beyond a limit takes
    that limit's color, and ``metadata`` lists those runs by their row number among the residuals,
    from 1, and by their ``run_labels`` from the analysis (None without them), the labels its other
    per-run lists use: a run left out for a missing response shifts the row numbers after it, not the
    labels. The limits are drawn as lines of the data, not as annotations, so that both stay in view
    when every run is well within them. ``connect`` joins the points in the order of ``x``.
    """
    found = _studentized(plot)
    if found is None:
        spare = (plot.analysis_results.get("model_summary") or {}).get("df_residual") or 0
        return ChartSpec(title=f"{title} - {_NOT_STUDENTIZED if spare < 2 else _FITTED_EXACTLY}", plot_type=plot_type)
    values, limits = found
    individual, simultaneous = limits["individual"], limits["simultaneous"]
    amber, red = DOE_PALETTE["threshold_me"], DOE_PALETTE["threshold_sme"]
    y_title = "Externally studentized residual"
    # (x, value, row) of each run that has a value, in the order of x.
    drawn = sorted(
        (float(at), float(value), row)
        for row, (at, value) in enumerate(zip(x, values, strict=True), start=1)
        if np.isfinite(value)
    )
    points = [{x_field: at, "residual": value} for at, value, _ in drawn]
    low, high = drawn[0][0], drawn[-1][0]

    def limit_lines(name: str, limit: float, color: str, dash: str) -> LayerSpec:
        # One line above zero and one below: the point without a value breaks the line between them.
        ends = [(low, limit), (high, limit), (high, None), (low, -limit), (high, -limit)]
        return LayerSpec(
            mark=MarkType.line,
            data=[{x_field: at, "residual": value} for at, value in ends],
            x=Encoding(field=x_field),
            y=Encoding(field="residual"),
            name=f"{name} limit ({100 * plot.confidence_level:g}%)",
            color=color,
            style={"dash": dash, "width": 1},
        )

    layers = [
        limit_lines("Individual", individual, amber, "dash"),
        limit_lines("Simultaneous", simultaneous, red, "solid"),
    ]
    if connect:
        layers.append(
            LayerSpec(
                mark=MarkType.line,
                data=points,
                x=Encoding(field=x_field),
                y=Encoding(field="residual"),
                name="Trend",
                color=DIAGNOSTIC_COLORS["residual"],
                opacity=0.4,
                style={"width": 1},
            )
        )
    layers.append(
        LayerSpec(
            mark=MarkType.scatter,
            data=points,
            x=Encoding(field=x_field, title=x_title),
            y=Encoding(field="residual", title=y_title),
            name="Residuals",
            style={
                "size": 8,
                "colors": [
                    red
                    if abs(value) > simultaneous
                    else amber
                    if abs(value) > individual
                    else DIAGNOSTIC_COLORS["residual"]
                    for _, value, _ in drawn
                ],
            },
        )
    )
    zero = Annotation(
        annotation_type=AnnotationType.reference_line,
        axis="y",
        value=0.0,
        label="",
        style={"color": DIAGNOSTIC_COLORS["reference_line"], "dash": "dash", "width": 1},
    )
    panel = PanelSpec(layers=layers, annotations=[zero], title=title, x_title=x_title, y_title=y_title)
    beyond = {
        name: sorted(row for _, value, row in drawn if abs(value) > limit)
        for name, limit in (("individual", individual), ("simultaneous", simultaneous))
    }
    labels = plot._get_residual_diagnostics().get("run_labels")  # none in results from before run_labels
    return ChartSpec(
        panels=[panel],
        title=title,
        plot_type=plot_type,
        metadata={
            "studentized": True,
            "confidence_level": plot.confidence_level,
            "n_residuals": len(drawn),
            "degrees_of_freedom": limits["degrees_of_freedom"],
            "individual_limit": individual,
            "simultaneous_limit": simultaneous,
            **{f"rows_beyond_{name}": rows for name, rows in beyond.items()},
            **{
                f"run_labels_beyond_{name}": None if labels is None else [labels[row - 1] for row in rows]
                for name, rows in beyond.items()
            },
        },
    )


# ---------------------------------------------------------------------------
# Actual by Predicted
# ---------------------------------------------------------------------------


#: How the title of the actual-by-predicted plot writes each number.
_SHOWN = {
    "rmse": lambda value: f"{value:.4g}",
    "r_squared": lambda value: f"{value:.4f}",
    "p_value": lambda value: "< 0.0001" if value < 1e-4 else f"{value:.4f}",
}


@register_plot("actual_vs_predicted")
class ActualVsPredictedPlot(BasePlot):
    """Actual by predicted: each run's observed response against the response the model fits to it.

    The points of a model that fits lie along the solid line, where the two are equal; their
    vertical distances from it are the residuals. The dashed horizontal line is the mean
    response, which is what a model of no term at all predicts for every run: the whole-model F
    test asks whether the points follow the solid line more closely than the dashed one. The
    title carries the root mean square error, R-squared and that test's p-value.

    With a transformation of the response, both axes are on the transformed scale, the scale
    the model is fitted on, and the axis titles name it.

    Data sources
    ------------
    Requires ``analysis_results`` with ``"residual_diagnostics"`` (``residuals`` and
    ``fitted_values``); the title's numbers come from ``"model_summary"`` when it is there.
    """

    def to_spec(self) -> ChartSpec:
        """Build an actual-by-predicted ChartSpec.

        Returns
        -------
        ChartSpec
        """
        diag = self._get_residual_diagnostics()
        residuals, fitted = diag.get("residuals", []), diag.get("fitted_values", [])
        if not residuals or not fitted:
            return ChartSpec(title="Actual by Predicted - no data")

        predicted = np.asarray(fitted, dtype=float)
        actual = predicted + np.asarray(residuals, dtype=float)
        summary = self.analysis_results.get("model_summary") or {}
        name = self.response_column or self.analysis_results.get("response_name") or "response"
        name = transform_label(summary, name)
        points = [
            {"predicted": float(p), "actual": float(a), "hover": f"row {i}: actual {a:.4g}, predicted {p:.4g}"}
            for i, (p, a) in enumerate(zip(predicted, actual, strict=True), start=1)
        ]
        low, high = float(min(predicted.min(), actual.min())), float(max(predicted.max(), actual.max()))
        layers = [
            LayerSpec(
                mark=MarkType.line,
                data=[{"predicted": low, "actual": low}, {"predicted": high, "actual": high}],
                x=Encoding(field="predicted", title=f"Predicted {name}"),
                y=Encoding(field="actual", title=f"Actual {name}"),
                name="Actual = predicted",
                color=DIAGNOSTIC_COLORS["fitted_line"],
                style={"width": 1},
            ),
            LayerSpec(
                mark=MarkType.scatter,
                data=points,
                x=Encoding(field="predicted", title=f"Predicted {name}"),
                y=Encoding(field="actual", title=f"Actual {name}"),
                name="Runs",
                color=DIAGNOSTIC_COLORS["residual"],
                style={"size": 8, "hover_field": "hover"},
            ),
        ]
        mean = float(actual.mean())
        mean_line = Annotation(
            annotation_type=AnnotationType.reference_line,
            axis="y",
            value=mean,
            label="mean",
            style={"color": DIAGNOSTIC_COLORS["reference_line"], "dash": "dash", "width": 1},
        )
        numbers = {
            "rmse": None if summary.get("mse_residual") is None else float(summary["mse_residual"]) ** 0.5,
            "r_squared": summary.get("r_squared"),
            "p_value": summary.get("f_p_value"),
        }
        shown = [
            f"{label} {_SHOWN[key](value)}"
            for key, label in (("rmse", "RMSE"), ("r_squared", "R\u00b2"), ("p_value", "p"))
            if (value := numbers[key]) is not None and np.isfinite(value)
        ]
        title = "Actual by Predicted" + (f": {', '.join(shown)}" if shown else "")
        panel = PanelSpec(
            layers=layers,
            annotations=[mean_line],
            title=title,
            x_title=f"Predicted {name}",
            y_title=f"Actual {name}",
        )
        return ChartSpec(
            panels=[panel],
            title=title,
            plot_type="actual_vs_predicted",
            metadata={"n_points": len(points), "mean": mean, **numbers},
        )


# ---------------------------------------------------------------------------
# Residuals vs Fitted
# ---------------------------------------------------------------------------


def _residuals_title(plot: BasePlot) -> str:
    """Title an axis of residuals, with the scale of the fit when its response was transformed."""
    scale = plot._transformed_name()
    return f"Residuals of {scale}" if scale else "Residuals"


@register_plot("residuals_vs_fitted")
class ResidualsVsFittedPlot(BasePlot):
    """Residuals vs fitted values plot.

    A random scatter with no pattern indicates a good model.  Funneling
    suggests heteroscedasticity; curvature suggests a missing term.

    With ``studentized=True`` each run's externally studentized residual is drawn in place of
    its residual, with the individual and the simultaneous limit (see :func:`_studentized`):
    the residuals of runs of high leverage are smaller than the others for the same error, and
    studentizing puts every run on one scale.

    Data sources
    ------------
    Requires ``analysis_results`` with ``"residual_diagnostics"`` key
    containing ``residuals`` and ``fitted_values`` arrays; with ``studentized=True``, also its
    ``externally_studentized_residuals`` and ``model_summary["df_residual"]``.
    """

    def to_spec(self) -> ChartSpec:
        """Build a residuals-vs-fitted ChartSpec.

        Returns
        -------
        ChartSpec
        """
        diag = self._get_residual_diagnostics()
        residuals = diag.get("residuals", [])
        fitted = diag.get("fitted_values", [])

        if not residuals or not fitted:
            return ChartSpec(title="Residuals vs Fitted - no data")

        # Name the response on the axis when it is known: "Fitted Conversion" reads at a glance.
        # A fit on a transform's scale is named on it: "Fitted log(Conversion)".
        named = self._transformed_name() or self.response_column
        x_title = f"Fitted {named}" if named else "Fitted Values"
        if self.studentized:
            return _studentized_chart(
                self,
                fitted,
                x_field="fitted",
                x_title=x_title,
                title="Studentized Residuals vs Fitted Values",
                plot_type="residuals_vs_fitted",
            )
        scatter_data = [
            {"fitted": f, "residual": r}
            for f, r in zip(fitted, residuals)  # noqa: B905
        ]
        scatter_layer = LayerSpec(
            mark=MarkType.scatter,
            data=scatter_data,
            x=Encoding(field="fitted", title=x_title),
            y=Encoding(field="residual", title=_residuals_title(self)),
            name="Residuals",
            color=DIAGNOSTIC_COLORS["residual"],
            style={"size": 8},
        )

        # Zero reference line
        annotations = [
            Annotation(
                annotation_type=AnnotationType.reference_line,
                axis="y",
                value=0.0,
                label="",
                style={"color": DIAGNOSTIC_COLORS["reference_line"], "dash": "dash", "width": 1},
            ),
        ]

        panel = PanelSpec(
            layers=[scatter_layer],
            annotations=annotations,
            title="Residuals vs Fitted Values",
            x_title=x_title,
            y_title=_residuals_title(self),
        )

        return ChartSpec(
            panels=[panel],
            title="Residuals vs Fitted Values",
            plot_type="residuals_vs_fitted",
        )


# ---------------------------------------------------------------------------
# Normal Probability Plot
# ---------------------------------------------------------------------------


@register_plot("normal_probability")
class NormalProbabilityPlot(BasePlot):
    """Normal probability (Q-Q) plot of residuals.

    Points should fall approximately on the reference line if residuals
    are normally distributed.

    The points are the raw residuals, observed less fitted, whatever ``studentized`` says. The
    ``i``-th smallest of ``n`` is at the normal quantile of the probability ``(i - 1/2) / n``, as on the
    half-normal and Daniel plots of effects. The line is the least-squares line through every point:
    its slope estimates the residuals' standard deviation, and a residual far from the others pulls it
    toward itself. The line of the plots of effects is another one, through the origin with Lenth's
    pseudo standard error as its slope, which the active effects do not pull.

    Data sources
    ------------
    Requires ``analysis_results`` with ``"residual_diagnostics"`` key
    containing ``residuals``.
    """

    def to_spec(self) -> ChartSpec:
        """Build a normal-probability ChartSpec.

        Returns
        -------
        ChartSpec
        """
        diag = self._get_residual_diagnostics()
        residuals = diag.get("residuals", [])

        if not residuals:
            return ChartSpec(title="Normal Probability Plot - no data")

        ordered = np.sort(np.asarray(residuals, dtype=float))
        theoretical = stats.norm.ppf(_plotting_positions(len(ordered)))
        # Least squares: the quantiles are symmetric about 0, so their mean is 0. One residual has no slope.
        intercept = float(ordered.mean())
        slope = float(theoretical @ ordered / (theoretical @ theoretical)) if len(ordered) > 1 else 0.0

        scatter_data = [
            {"theoretical": float(t), "ordered": float(o)}
            for t, o in zip(theoretical, ordered)  # noqa: B905
        ]
        scatter_layer = LayerSpec(
            mark=MarkType.scatter,
            data=scatter_data,
            x=Encoding(field="theoretical", title="Theoretical Quantiles"),
            y=Encoding(field="ordered", title=f"Ordered {_residuals_title(self)}"),
            name="Residuals",
            color=DIAGNOSTIC_COLORS["residual"],
            style={"size": 8},
        )

        # Reference line
        t_min, t_max = min(theoretical), max(theoretical)
        ref_data = [
            {"theoretical": float(t_min), "ordered": intercept + slope * t_min},
            {"theoretical": float(t_max), "ordered": intercept + slope * t_max},
        ]
        ref_layer = LayerSpec(
            mark=MarkType.line,
            data=ref_data,
            x=Encoding(field="theoretical"),
            y=Encoding(field="ordered"),
            name="Reference Line",
            color=DIAGNOSTIC_COLORS["normal_line"],
            style={"dash": "dash"},
        )

        panel = PanelSpec(
            layers=[scatter_layer, ref_layer],
            title="Normal Probability Plot",
            x_title="Theoretical Quantiles",
            y_title=f"Ordered {_residuals_title(self)}",
        )

        return ChartSpec(
            panels=[panel],
            title="Normal Probability Plot",
            plot_type="normal_probability",
        )


# ---------------------------------------------------------------------------
# Residuals vs Run Order
# ---------------------------------------------------------------------------


def _fitted_rows(rows: list[dict[str, Any]], analysis: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the rows of ``rows`` that the residuals of ``analysis`` belong to, in their order.

    The fit leaves out a run with a missing value, so ``rows`` (every run) can be longer than the
    residuals. The analysis's ``run_labels`` then pick the fitted runs when they are positions in
    ``rows``, as through the tools. A frame's own index is not (one from 1, or one left in the order
    of a sort), so they are taken as positions only when each picked row's response, on the fit's
    scale (after its ``transform``), is its run's response in the fit: the fitted value plus the
    residual. Otherwise ``rows`` is returned as it is.
    """
    import pandas as pd  # noqa: PLC0415

    diag, response = analysis.get("residual_diagnostics") or {}, analysis.get("response_name")
    labels, fitted, residuals = diag.get("run_labels"), diag.get("fitted_values"), diag.get("residuals") or []
    n_runs = len(residuals)
    if response is None or len(rows) <= n_runs or not isinstance(fitted, list) or len(fitted) != n_runs:
        return rows
    if not isinstance(labels, list) or not all(type(at) is int and 0 <= at < len(rows) for at in labels):
        return rows
    if len(labels) != n_runs or len(set(labels)) != n_runs:
        return rows
    # As the analysis reads them: a number given as text, or as a numpy scalar, is a number.
    given = pd.to_numeric(pd.Series([rows[at].get(response) for at in labels], dtype=object), errors="coerce")
    try:
        with np.errstate(all="ignore"):
            picked = to_model_scale(given.to_numpy(float), analysis.get("model_summary") or {})
    except ValueError:  # a value outside the transform's range is not a fitted run's
        return rows
    observed = np.add(fitted, residuals, dtype=float)
    if not np.allclose(picked, observed, rtol=1e-9, atol=1e-9 * np.abs(observed).max()):
        return rows
    return [rows[at] for at in labels]


def _run_order(diag: dict[str, Any], analysis: dict[str, Any], rows: list[dict[str, Any]]) -> np.ndarray | None:
    """Return each residual's position in run order, or None when it is not known.

    The analysis's own, ``run_order["positions"]``, when it had a run order: it is in the residuals' order
    whatever ``rows`` holds (#1679). Otherwise the ``RunOrder`` of the rows the residuals belong to.
    A ``run_order`` that is not the analysis's entry (a list written by hand) is not read.
    """
    run_order = diag.get("run_order")
    positions = run_order.get("positions") if isinstance(run_order, dict) else None
    if positions is not None:
        return run_order_positions(positions, len(diag["residuals"]))
    return run_order_positions([row.get("RunOrder") for row in _fitted_rows(rows, analysis)], len(diag["residuals"]))


@register_plot("residuals_vs_order")
class ResidualsVsOrderPlot(BasePlot):
    """Residuals vs run order plot.

    Time-dependent patterns (trends, cycles) indicate violated
    independence assumptions.

    Data sources
    ------------
    Requires ``analysis_results`` with ``"residual_diagnostics"`` key
    containing ``residuals``. The residuals are drawn in run order: the one the
    analysis used, its ``run_order["positions"]``, when its data had a ``RunOrder``
    column with a distinct number for each run, whatever the order of the rows of
    ``design_data``. Without it, the
    ``RunOrder`` column of ``design_data`` in the residuals' order, when it gives
    each residual a distinct number; otherwise the rows' order, which hides a drift
    when the rows are in standard order. ``design_data`` may then also hold every
    run, a run left out of the fit for a missing value among them, when the
    analysis's ``run_labels`` are the fitted runs' positions in it, as through the
    tools (see :func:`_fitted_rows`).

    With ``studentized=True`` each run's externally studentized residual is drawn in place of
    its residual, with the individual and the simultaneous limit (see :func:`_studentized`); it
    then also needs ``externally_studentized_residuals`` and ``model_summary["df_residual"]``.
    """

    def to_spec(self) -> ChartSpec:
        """Build a residuals-vs-order ChartSpec.

        Returns
        -------
        ChartSpec
        """
        diag = self._get_residual_diagnostics()
        residuals = diag.get("residuals", [])

        if not residuals:
            return ChartSpec(title="Residuals vs Order - no data")

        order = _run_order(diag, self.analysis_results, self.design_data)
        positions = range(1, len(residuals) + 1) if order is None else order.tolist()
        if self.studentized:
            return _studentized_chart(
                self,
                list(positions),
                x_field="run_order",
                x_title="Run Order",
                title="Studentized Residuals vs Run Order",
                plot_type="residuals_vs_order",
                connect=True,
            )
        scatter_data = sorted(
            ({"run_order": p, "residual": float(r)} for p, r in zip(positions, residuals, strict=True)),
            key=lambda point: point["run_order"],
        )
        scatter_layer = LayerSpec(
            mark=MarkType.scatter,
            data=scatter_data,
            x=Encoding(field="run_order", title="Run Order"),
            y=Encoding(field="residual", title=_residuals_title(self)),
            name="Residuals",
            color=DIAGNOSTIC_COLORS["residual"],
            style={"size": 8},
        )

        # Connect points with thin line to show trends
        line_layer = LayerSpec(
            mark=MarkType.line,
            data=scatter_data,
            x=Encoding(field="run_order"),
            y=Encoding(field="residual"),
            name="Trend",
            color=DIAGNOSTIC_COLORS["residual"],
            opacity=0.4,
            style={"width": 1},
        )

        annotations = [
            Annotation(
                annotation_type=AnnotationType.reference_line,
                axis="y",
                value=0.0,
                label="",
                style={"color": DIAGNOSTIC_COLORS["reference_line"], "dash": "dash", "width": 1},
            ),
        ]

        panel = PanelSpec(
            layers=[line_layer, scatter_layer],
            annotations=annotations,
            title="Residuals vs Run Order",
            x_title="Run Order",
            y_title=_residuals_title(self),
        )

        return ChartSpec(
            panels=[panel],
            title="Residuals vs Run Order",
            plot_type="residuals_vs_order",
        )


# ---------------------------------------------------------------------------
# Box-Cox Transformation Plot
# ---------------------------------------------------------------------------


#: The step through the profile's grid of powers, 0.001 apart, that the line is drawn at: 0.025.
_BOX_COX_STEP = 25


@register_plot("box_cox")
class BoxCoxPlot(BasePlot):
    """Box-Cox log-likelihood profile plot.

    Shows the log-likelihood of the fitted model as a function of lambda, with the line that
    bounds the confidence interval. The optimal lambda is at the peak. The likelihood at each
    lambda is that of the model of ``analysis_results`` fitted to the response at that power,
    so the peak and the interval are those of ``analyze_experiment(..., analysis_type="box_cox")``.
    Where that analysis withholds lambda, as with fewer than two residual degrees of freedom or an
    exact fit, nothing is drawn: the title says that no power can be chosen, and the text below it,
    ``metadata["reason"]``, is the analysis's reason.

    Without a fitted model the profile is of the response alone, about its mean, and the title
    says so: with real effects the response's own distribution says nothing of the model's errors.

    Data sources
    ------------
    Requires ``design_data`` with ``response_column`` (the untransformed response, all values
    positive). With ``analysis_results`` it also needs the columns that the model's formula
    names: the residuals and fitted values alone do not hold the model to fit again.
    """

    def to_spec(self) -> ChartSpec:
        """Build a Box-Cox ChartSpec.

        Returns
        -------
        ChartSpec

        Raises
        ------
        ValueError
            If ``design_data`` lacks a column that the fitted model's formula names, its runs are not
            those the model was fitted to, or the fit is weighted.
        """
        found = self._response_and_model()
        if found is None or not len(found[0]):
            return ChartSpec(title="Box-Cox Plot - insufficient data: pass design_data with the response column")
        y, exog = found
        if np.any(y <= 0):
            return ChartSpec(title="Box-Cox Plot - requires all positive response values")

        profile = _profile(y, np.ones((len(y), 1)) if exog is None else exog)
        if profile.withheld:  # the analysis gives no lambda either, for the same reason
            return ChartSpec(title="Box-Cox Plot - no power can be chosen", metadata={"reason": profile.withheld})
        title = "Box-Cox Transformation" + (" of the Response Alone" if exog is None else "")

        # The scaled power's sum of squares holds the transform's Jacobian: this is the log-likelihood at each lambda.
        lambdas = [float(lam) for lam in profile.grid[::_BOX_COX_STEP]]
        log_likes = [float(-len(y) / 2 * np.log(value / len(y))) for value in profile.values[::_BOX_COX_STEP]]
        best_lambda = profile.lmbda
        best_ll = float(-len(y) / 2 * np.log(profile.s_min / len(y)))
        at_end = best_lambda in (lambdas[0], lambdas[-1])

        # The interval: log-likelihood within chi2(1)/2 of the maximum
        ci_threshold = best_ll - stats.chi2.ppf(self.confidence_level, 1) / 2.0

        # Build data
        line_data = [
            {"lambda": float(l), "log_likelihood": ll}
            for l, ll in zip(lambdas, log_likes)  # noqa: B905, E741
        ]
        line_layer = LayerSpec(
            mark=MarkType.line,
            data=line_data,
            x=Encoding(field="lambda", title="λ"),
            y=Encoding(field="log_likelihood", title="Log-Likelihood"),
            name="Log-Likelihood",
            color=DOE_PALETTE["primary"],
        )

        # Optimal point
        opt_data = [{"lambda": best_lambda, "log_likelihood": best_ll}]
        opt_layer = LayerSpec(
            mark=MarkType.scatter,
            data=opt_data,
            x=Encoding(field="lambda"),
            y=Encoding(field="log_likelihood"),
            name=f"Optimal λ = {best_lambda:.2f}" + (", the end of the range searched" if at_end else ""),
            color=DOE_PALETTE["negative"],
            style={"size": 12, "symbol": "diamond"},
        )

        # Annotations: optimal lambda line + CI threshold
        annotations = [
            Annotation(
                annotation_type=AnnotationType.reference_line,
                axis="x",
                value=best_lambda,
                label=f"λ = {best_lambda:.2f}",
                style={"color": DOE_PALETTE["negative"], "dash": "dash", "width": 1},
            ),
            Annotation(
                annotation_type=AnnotationType.reference_line,
                axis="y",
                value=ci_threshold,
                label=f"{self.confidence_level * 100:.0f}% CI",
                style={"color": DOE_PALETTE["zero_line"], "dash": "dot", "width": 1},
            ),
        ]

        # Common lambda reference lines
        for special_lam, label in [(-1, "1/y"), (0, "ln(y)"), (0.5, "√y"), (1, "y")]:
            annotations.append(
                Annotation(
                    annotation_type=AnnotationType.reference_line,
                    axis="x",
                    value=special_lam,
                    label=label,
                    style={"color": DOE_PALETTE["grid"], "dash": "dot", "width": 1},
                )
            )

        panel = PanelSpec(
            layers=[line_layer, opt_layer],
            annotations=annotations,
            title=title,
            x_title="λ (Power Parameter)",
            y_title="Log-Likelihood",
        )

        return ChartSpec(
            panels=[panel],
            title=title,
            plot_type="box_cox",
            metadata={"optimal_lambda": best_lambda},
        )

    def _response_and_model(self) -> tuple[np.ndarray, np.ndarray | None] | None:
        """Return the measured responses and the fitted model's matrix at their runs, or None without the responses.

        The matrix is None when ``analysis_results`` holds no model. Its columns span what the analysis
        fitted, which is all that the residual sum of squares depends on. The formula is written in the
        factors' own units, so runs in coded units are put back in them first.
        """
        frame = pd.DataFrame(_own_runs(self))
        if self.response_column not in frame.columns:
            return None
        # A run without a response is not in the fit, nor in the profile (#1679).
        frame = frame.dropna(subset=[self.response_column])
        formula = (self.analysis_results.get("model_summary") or {}).get("formula", "")
        if "~" not in formula:
            return frame[self.response_column].to_numpy(dtype=float), None
        if self.analysis_results["model_summary"].get("weights"):
            _refuse_weights(["box_cox"])
        # The block contrasts a blocked fit's formula names, as the analysis makes them.
        data, _, _ = _add_block_term(frame, "y ~ 1", "main_effects")
        rhs = formula.split("~", 1)[1]
        stand_ins = stand_ins_for(rhs, data.columns)
        rhs, data = with_stand_ins(rhs, stand_ins), data.rename(columns=stand_ins)
        data = _safe_formula_data(rhs, data, list(data.columns), stand_ins)
        with np.errstate(all="ignore"):  # a log of a setting below 0: refused just below
            exog = dmatrix(rhs, data, eval_env=sum_coding_env(), return_type="dataframe")
        self._check_runs(rhs, data, exog)
        return frame.loc[exog.index, self.response_column].to_numpy(dtype=float), exog.to_numpy(dtype=float)

    def _check_runs(self, rhs: str, data: pd.DataFrame, exog: pd.DataFrame) -> None:
        """Refuse runs that do not give the analysis's fit, as runs in other units than its formula's may not.

        ``np.log(T)`` is undefined on coded runs or means another term, and so does ``I(T ** 2)`` without ``T``. The
        shape of a formula does not say so as surely as the fit: every run of the analysis gives its residual sum of
        squares again. With fewer runs, which have a sum of their own, only a term that is undefined is refused.

        Raises
        ------
        ValueError
            If the model fitted to these runs is not the analysis's.
        """
        summary = self.analysis_results["model_summary"]
        x, y = exog.to_numpy(dtype=float), data.loc[exog.index, self.response_column].to_numpy(dtype=float)
        complete = data.dropna(subset=[name for name in data.columns if _references(rhs, name)])
        if not np.isfinite(x).all():
            same = False
        elif len(y) == summary.get("n_obs"):
            y = to_model_scale(y, summary)
            residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
            # A saturated fit has no residual mean square, and a residual sum of squares of 0.
            expected = summary["mse_residual"] * summary["df_residual"] if summary["df_residual"] else 0.0
            same = bool(np.isclose(residual @ residual, expected, rtol=1e-6, atol=1e-12 * float(y @ y)))
        else:  # some of the runs, or others: every term is defined at each of them
            same = len(complete) == len(y)
        if not same:
            raise ValueError(
                f"The runs in design_data are not those the model{rhs.rstrip()} was fitted to: a term of it is "
                "undefined at some of them, or its fit to them is another one. The formula is in the factors' own "
                "units: pass the runs as they were analyzed, or ask analyze_experiment for the 'coefficients' too, "
                "whose factor_coding puts coded runs back in those units."
            )
