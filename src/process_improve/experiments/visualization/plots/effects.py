"""Factor-effect plots: main effects, interaction, and perturbation.

These plots show how each factor (and factor pairs) affect the response.
They operate on raw design data or analysis results.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from process_improve.experiments.designs_utils import RESERVED_COLUMN_NAMES
from process_improve.experiments.visualization.plots.registry import BasePlot, register_plot
from process_improve.experiments.visualization.plots.surfaces import _build_coef_map, _evaluate_model
from process_improve.visualization.colors import DOE_PALETTE, FACTOR_COLORS
from process_improve.visualization.spec import (
    Annotation,
    ChartSpec,
    Encoding,
    LayerSpec,
    PanelSpec,
)
from process_improve.visualization.types import AnnotationType, MarkType, ScaleType

# ---------------------------------------------------------------------------
# Main-effects plot
# ---------------------------------------------------------------------------


#: Runs that differ by less than this in the other factors' mean squares are balanced over a factor's levels.
_BALANCED = 1e-9
#: Most panels in one row of the main-effects plot.
_PANELS_PER_ROW = 4


def _round_outward(low: float, high: float) -> tuple[float, float]:
    """Widen a range to round ends: whole multiples of 1, 2 or 5 times a power of ten, about a tenth of the range."""
    tenth = (high - low) / 10.0
    power = 10.0 ** math.floor(math.log10(tenth))
    step = next(multiple * power for multiple in (1, 2, 5, 10) if multiple * power >= tenth)
    return round(math.floor(low / step) * step, 10), round(math.ceil(high / step) * step, 10)


def _bends_with_other_squares(df: pd.DataFrame, factors: list[str], response: str) -> list[str]:
    """Return the plotted factors whose level means also differ by the other factors' squares.

    The mean response at a level of a factor averages the other factors' quadratic effects
    over the runs at that level. Where the other factors' squares (each coded -1 to +1 over
    its own range) average the same at every level, they cancel from the differences between
    the level means, as in a full three-level factorial. Where they do not, a bend in the
    joined means is part theirs: in a definitive screening design the middle level of a
    factor is run with every other factor at an end, and its ends are not; the center runs
    of a two-level design have every factor at its middle at once. Only a factor of three
    or more levels can show a bend, so only those are returned.
    """
    numeric = [
        str(name)
        for name in df.columns
        if name != response and name not in RESERVED_COLUMN_NAMES and pd.api.types.is_numeric_dtype(df[name])
    ]
    values = df[numeric].astype(float)
    half = (values.max() - values.min()) / 2.0
    varying = [name for name in numeric if half[name] > 0]
    squares = ((values[varying] - (values[varying].max() + values[varying].min()) / 2.0) / half[varying]) ** 2
    affected = []
    for factor in factors:
        if factor not in varying or values[factor].nunique() < 3:
            continue
        by_level = squares.drop(columns=factor).groupby(values[factor]).mean()
        if ((by_level.max() - by_level.min()) > _BALANCED).any():
            affected.append(factor)
    return affected


@register_plot("main_effects")
class MainEffectsPlot(BasePlot):
    """Main-effects plot: the runs and the mean response at each level, one panel for each factor.

    Each panel has its own factor axis, in the factor's own units: a numeric axis for a
    numeric factor, a category axis for a factor given as labels. The panels share one
    response axis, so a steep line in one panel is a larger effect than a flat line in
    another. The runs are drawn as points behind the line that joins the level means, and
    the grand mean is a dotted line across each panel.

    The line is dashed for a factor whose level means also differ by the other factors'
    squares (:func:`_bends_with_other_squares`): a bend in it is not that factor's curvature
    alone. The title says so, and ``metadata["notes"]`` names the factors.

    Data sources
    ------------
    Requires ``design_data`` with ``response_column``, or
    ``analysis_results`` containing ``effects``.
    """

    def to_spec(self) -> ChartSpec:
        """Build a main-effects ChartSpec.

        Returns
        -------
        ChartSpec
        """
        df = self._get_design_df()
        if df is None or df.empty:
            return ChartSpec(title="Main Effects Plot - no data")

        response = self.response_column or self._infer_response(df)
        if response is None or response not in df.columns:
            return ChartSpec(title="Main Effects Plot - no response column")

        factors = self.factors_to_plot or self._get_factor_names() or [c for c in df.columns if c != response]
        factors = [factor for factor in factors if factor in df.columns]
        if not factors:
            return ChartSpec(title="Main Effects Plot - no factors")

        grand_mean = float(df[response].mean())
        low, high = float(df[response].min()), float(df[response].max())
        margin = 0.05 * (high - low) or 1.0
        shared = _round_outward(low - margin, high + margin)  # one response axis for every panel
        bent = _bends_with_other_squares(df, factors, response)
        columns = min(len(factors), _PANELS_PER_ROW)

        panels: list[PanelSpec] = []
        for i, factor in enumerate(factors):
            numeric = pd.api.types.is_numeric_dtype(df[factor])
            label = self.factor_labels.get(factor, factor)
            runs = df.sort_values(factor, kind="stable")  # sorted, so that a category axis lists the levels in order
            setting = runs[factor].astype(float) if numeric else runs[factor].astype(str)
            means = runs[response].groupby(setting, sort=True).mean()
            x = Encoding(field="level", title=label, scale=ScaleType.linear if numeric else ScaleType.category)
            run_layer = LayerSpec(
                mark=MarkType.scatter,
                data=[{"level": lv, "response": float(y)} for lv, y in zip(setting, runs[response], strict=True)],
                x=x,
                y=Encoding(field="response", title=response, domain=shared),
                name="Runs",
                color=DOE_PALETTE["neutral"],
                opacity=0.5,
                style={"size": 6, **({} if i == 0 else {"show_legend": False})},  # one legend entry for the runs
            )
            mean_layer = LayerSpec(
                mark=MarkType.line,
                data=[{"level": lv, "mean_response": float(m), "factor": factor} for lv, m in means.items()],
                x=x,
                y=Encoding(field="mean_response", title=f"Mean {response}", domain=shared),
                name=label,
                color=FACTOR_COLORS[i % len(FACTOR_COLORS)],
                style={"show_points": True, "width": 2, "dash": "dash" if factor in bent else "solid"},
            )
            grand = Annotation(
                annotation_type=AnnotationType.reference_line,
                axis="y",
                value=grand_mean,
                label=f"Grand Mean = {grand_mean:.2f}" if i == 0 else "",
                style={"color": DOE_PALETTE["zero_line"], "dash": "dot", "width": 1},
            )
            panels.append(
                PanelSpec(
                    layers=[run_layer, mean_layer],
                    annotations=[grand],
                    x_title=label,
                    y_title=f"{response} (runs and level means)" if i % columns == 0 else "",
                )
            )

        notes = []
        if bent:
            notes.append(
                f"The level means of {', '.join(bent)} are joined by a dashed line: the squares of the other factors "
                "do not average the same at each of its levels in this design, so a bend in the line is not that "
                "factor's curvature alone. Fit a model with squared terms to tell them apart."
            )
        return ChartSpec(
            panels=panels,
            title="Main Effects Plot" + (": a dashed line's bend is not one factor's curvature alone" if bent else ""),
            plot_type="main_effects",
            layout="grid",
            columns=columns,
            metadata={"grand_mean": grand_mean, "response_range": list(shared), "notes": notes},
        )

    def _get_design_df(self) -> pd.DataFrame | None:
        """Build a DataFrame from design_data or analysis_results."""
        if self.design_data:
            return pd.DataFrame(self.design_data)
        return None

    def _infer_response(self, df: pd.DataFrame) -> str | None:
        """Guess the response column (last column or 'y')."""
        if "y" in df.columns:
            return "y"
        # Last column that isn't a typical factor name
        return df.columns[-1]


# ---------------------------------------------------------------------------
# Interaction plot
# ---------------------------------------------------------------------------


@register_plot("interaction")
class InteractionPlot(BasePlot):
    """Interaction plot for two factors.

    For each level of factor A, plots the mean response across levels
    of factor B.  Non-parallel lines indicate an interaction effect.

    Data sources
    ------------
    Requires ``design_data`` with ``response_column`` and
    ``factors_to_plot`` (exactly 2 factors).
    """

    def to_spec(self) -> ChartSpec:
        """Build an interaction ChartSpec.

        Returns
        -------
        ChartSpec
        """
        df = self._get_design_df()
        if df is None or df.empty:
            return ChartSpec(title="Interaction Plot - no data")

        response = self.response_column or self._infer_response(df)
        if response is None or response not in df.columns:
            return ChartSpec(title="Interaction Plot - no response column")

        factors = self.factors_to_plot or self._get_factor_names()
        if len(factors) < 2:
            return ChartSpec(title="Interaction Plot - need at least 2 factors")

        factor_a, factor_b = factors[0], factors[1]
        if factor_a not in df.columns or factor_b not in df.columns:
            return ChartSpec(title=f"Interaction Plot - factors {factor_a}, {factor_b} not in data")

        levels_a = sorted(df[factor_a].unique())
        levels_b = sorted(df[factor_b].unique())

        # One line per level of factor_a, x-axis = factor_b levels
        layers: list[LayerSpec] = []
        for i, lv_a in enumerate(levels_a):
            subset = df[df[factor_a] == lv_a]
            means = []
            for lv_b in levels_b:
                cell = subset[subset[factor_b] == lv_b]
                means.append(float(cell[response].mean()) if len(cell) > 0 else None)

            data = [
                {"level_b": str(lb), "mean_response": m}
                for lb, m in zip(levels_b, means)  # noqa: B905
                if m is not None
            ]

            color = FACTOR_COLORS[i % len(FACTOR_COLORS)]
            layer = LayerSpec(
                mark=MarkType.line,
                data=data,
                x=Encoding(field="level_b", title=factor_b, scale=ScaleType.category),
                y=Encoding(field="mean_response", title=f"Mean {response}"),
                name=f"{factor_a} = {lv_a}",
                color=color,
                style={"show_points": True, "width": 2},
            )
            layers.append(layer)

        panel = PanelSpec(
            layers=layers,
            title=f"Interaction: {factor_a} x {factor_b}",
            x_title=factor_b,
            y_title=f"Mean {response}",
        )

        return ChartSpec(
            panels=[panel],
            title=f"Interaction Plot: {factor_a} x {factor_b}",
            plot_type="interaction",
        )

    def _get_design_df(self) -> pd.DataFrame | None:
        """Build a DataFrame from design_data."""
        if self.design_data:
            return pd.DataFrame(self.design_data)
        return None

    def _infer_response(self, df: pd.DataFrame) -> str | None:
        """Guess the response column."""
        if "y" in df.columns:
            return "y"
        return df.columns[-1]


# ---------------------------------------------------------------------------
# Perturbation plot
# ---------------------------------------------------------------------------


@register_plot("perturbation")
class PerturbationPlot(BasePlot):
    """Perturbation plot: one factor at a time, the others held.

    Sweeps each factor from -1 to +1 in coded units while every other factor stays at its
    ``hold_values`` entry, or at the center (0) without one. Each trace is the fitted model
    along that line, so every trace passes through the model's prediction at the hold point,
    where the swept factor is at its own hold value. Requires a fitted model (coefficients
    from analysis results).

    Data sources
    ------------
    Requires ``analysis_results`` with ``"coefficients"`` key.
    """

    def to_spec(self) -> ChartSpec:
        """Build a perturbation ChartSpec.

        Returns
        -------
        ChartSpec
        """
        coefficients = self._get_coefficients()
        if not coefficients:
            return ChartSpec(title="Perturbation Plot - no coefficients")

        factors = self.factors_to_plot or self._get_factor_names()
        if not factors:
            return ChartSpec(title="Perturbation Plot - no factors")

        # The model is evaluated at each point's full setting, as the contour and surface plots do it:
        # a held factor then keeps its own square and its interactions with the other held factors.
        coef_map = _build_coef_map(coefficients)
        sweep = np.linspace(-1, 1, 50)
        layers: list[LayerSpec] = []

        for i, factor in enumerate(factors):
            data = [
                {
                    "coded_level": float(x),
                    "predicted": float(_evaluate_model(coef_map, {**self.hold_values, factor: x})),
                }
                for x in sweep
            ]
            color = FACTOR_COLORS[i % len(FACTOR_COLORS)]
            layer = LayerSpec(
                mark=MarkType.line,
                data=data,
                x=Encoding(field="coded_level", title="Coded Factor Level"),
                y=Encoding(field="predicted", title="Predicted Response"),
                name=factor,
                color=color,
                style={"width": 2},
            )
            layers.append(layer)

        panel = PanelSpec(
            layers=layers,
            title="Perturbation Plot",
            x_title="Coded Factor Level" + ("" if self.hold_values else " (Deviation from Center)"),
            y_title="Predicted Response",
        )

        return ChartSpec(
            panels=[panel],
            title="Perturbation Plot",
            plot_type="perturbation",
        )
