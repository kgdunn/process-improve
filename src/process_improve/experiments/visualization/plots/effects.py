"""Factor-effect plots: main effects, interaction, and perturbation.

These plots show how each factor (and factor pairs) affect the response.
They operate on raw design data or analysis results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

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


@register_plot("main_effects")
class MainEffectsPlot(BasePlot):
    """Main-effects plot: the average response at each level of each factor, one panel per factor.

    Each panel has its factor's own axis, in its own units, with its levels as categories, so a
    factor at 195 to 205 does not crowd one at -1 to 1, and a categorical factor's levels are
    drawn by name. The runs are drawn behind the averages, and the panels share the response
    axis, so the slopes compare. A flat line indicates no effect; a steep line a large effect.

    The average at a factor's middle level holds whatever the other factors' squares are in
    those runs. Where they differ between its levels, as in a definitive screening design or a
    central composite design, a bend in the line need not be this factor's own curvature: the
    panel's title is marked with an asterisk, and the chart's title says why.

    Data sources
    ------------
    Requires ``design_data`` with ``response_column``.
    """

    def to_spec(self) -> ChartSpec:
        """Build a main-effects ChartSpec, one panel per factor.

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

        # The factors, without the response, which is among the columns found when it was not named.
        found = [f for f in self._get_factor_names() or df.columns if f in df.columns and f != response]
        factors = [f for f in self.factors_to_plot or found if f in df.columns and f != response]
        squares = _coded_squares(df, found)
        grand_mean = float(df[response].mean())
        panels = [
            self._factor_panel(df, factor, response, i, grand_mean, squares.drop(columns=factor, errors="ignore"))
            for i, factor in enumerate(factors)
        ]
        marked = any(panel.title.endswith(_MIDDLE_MARK) for panel in panels)
        return ChartSpec(
            panels=panels,
            title=f"Main Effects Plot ({_MIDDLE_NOTE})" if marked else "Main Effects Plot",
            plot_type="main_effects",
            layout="grid" if len(panels) > 1 else "single",
            columns=min(len(panels), 4) or 1,
        )

    def _factor_panel(
        self, df: pd.DataFrame, factor: str, response: str, index: int, grand_mean: float, squares: pd.DataFrame
    ) -> PanelSpec:
        """Return one factor's panel: its runs, the line through its averages, and the grand mean."""
        runs = df[[factor, response]].dropna().sort_values(factor, kind="stable")
        levels = list(dict.fromkeys(runs[factor]))  # sorted, so the runs reach the categories in level order
        averages = runs.groupby(factor, sort=True)[response].mean()
        label = self.factor_labels.get(factor, factor)
        title = label
        if len(levels) > 2 and _middle_holds_squares(df[factor], squares):
            title = f"{label}{_MIDDLE_MARK}"
        x = Encoding(field="level", title=label, scale=ScaleType.category)
        y = Encoding(field="mean_response", title=f"Mean {response}")
        points = LayerSpec(
            mark=MarkType.scatter,
            data=[{"level": str(lv), "mean_response": float(v)} for lv, v in runs.itertuples(index=False)],
            x=x,
            y=y,
            name="Runs",
            color=DOE_PALETTE["neutral"],
            opacity=0.5,
            style={"size": 6, "show_legend": index == 0},
        )
        line = LayerSpec(
            mark=MarkType.line,
            data=[{"level": str(lv), "mean_response": float(averages[lv]), "factor": factor} for lv in levels],
            x=x,
            y=y,
            name=label,
            color=FACTOR_COLORS[index % len(FACTOR_COLORS)],
            style={"show_points": True, "width": 2},
        )
        grand = Annotation(
            annotation_type=AnnotationType.reference_line,
            axis="y",
            value=grand_mean,
            label=f"Grand Mean = {grand_mean:.2f}" if index == 0 else "",
            style={"color": DOE_PALETTE["zero_line"], "dash": "dot", "width": 1},
        )
        return PanelSpec(
            layers=[points, line],
            annotations=[grand],
            title=title,
            x_title=label,
            y_title=f"Mean {response}" if index == 0 else "",
            backend_hints={"share_y": True},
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


#: The mark on the title of a factor whose middle average holds other factors' squares, and what it says.
_MIDDLE_MARK = " *"
_MIDDLE_NOTE = "* the middle average holds other factors' squares: a bend need not be the factor's own"


def _coded_squares(df: pd.DataFrame, factors: list[str]) -> pd.DataFrame:
    """Return the square of each numeric factor with three or more levels, coded to -1 to +1 by its range."""
    numeric = df[[f for f in factors if f in df.columns]].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.loc[:, (numeric.nunique() > 2) & numeric.notna().all()]
    low, high = numeric.min(), numeric.max()
    return ((numeric - (low + high) / 2) / ((high - low) / 2)) ** 2


def _middle_holds_squares(levels: pd.Series, squares: pd.DataFrame) -> bool:
    """Say whether the average of another factor's square differs between this factor's levels.

    Then the average at each level holds a different amount of that factor's curvature, and
    the line through the averages bends where this factor may have none of its own.
    """
    if squares.empty:
        return False
    by_level = squares.groupby(levels.to_numpy()).mean()
    return not np.allclose(by_level, by_level.iloc[0], atol=1e-9)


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
