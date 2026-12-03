"""Significance plots: Pareto, half-normal, Daniel (normal QQ), and the reference distribution of averages.

The first three help identify which effects are statistically significant in
unreplicated or replicated factorial experiments.  They consume the
``effects`` and/or ``lenth_method`` keys from
:func:`~process_improve.experiments.analysis.analyze_experiment`. The reference
distribution judges a factor's averages, from
:func:`~process_improve.experiments.least_squares_means`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from process_improve.experiments._analyses.lenth import _pseudo_standard_error
from process_improve.experiments.visualization.plots.registry import BasePlot, register_plot
from process_improve.visualization.colors import DOE_PALETTE
from process_improve.visualization.spec import (
    Annotation,
    ChartSpec,
    Encoding,
    LayerSpec,
    PanelSpec,
    significance_threshold,
)
from process_improve.visualization.types import MarkType, ScaleType

# ---------------------------------------------------------------------------
# Lenth's margins at the plot's confidence level
# ---------------------------------------------------------------------------


#: The level assumed for Lenth margins that do not say which level they were computed at;
#: ``analyze_experiment`` reports its own as ``significance_level``, 0.05 by default.
_LENTH_ANALYSIS_ALPHA = 0.05


def _lenth_margins(lenth: dict[str, Any], confidence_level: float) -> tuple[float | None, float | None, str, bool]:
    """Return Lenth's ME and SME at ``alpha = 1 - confidence_level``, their label suffix, and if recomputed.

    ``analyze_experiment`` reports the margins at its ``significance_level`` (0.05 unless
    asked otherwise). At another level they are recomputed from the pseudo standard error
    and the number of effects ``m``, by the analysis's own formulas (Lenth, 1989):
    ``ME = t(1 - alpha/2, m/3) * PSE`` and ``SME = t(gamma, m/3) * PSE`` with
    ``gamma = (1 + (1 - alpha)**(1/m)) / 2``. Without a PSE the reported margins are
    drawn, labeled with the level they were computed at; so are margins the analysis
    simulated (``margins="simulated"``), which no t quantile rebuilds.
    """
    alpha = round(1.0 - confidence_level, 10)
    analysis_alpha = float(lenth.get("significance_level", lenth.get("alpha", _LENTH_ANALYSIS_ALPHA)))
    pse = lenth.get("PSE")
    m = len(lenth.get("effects", []))
    if abs(alpha - analysis_alpha) < 1e-12 or pse is None or m == 0 or lenth.get("margins") == "simulated":
        return lenth.get("ME"), lenth.get("SME"), f" (α={analysis_alpha:g})", False  # noqa: RUF001
    df = m / 3.0
    gamma = (1.0 + (1.0 - alpha) ** (1.0 / m)) / 2.0
    me = float(stats.t.ppf(1.0 - alpha / 2.0, df) * pse)
    sme = float(stats.t.ppf(gamma, df) * pse)
    return me, sme, f" (α={alpha:g})", True  # noqa: RUF001


# ---------------------------------------------------------------------------
# Pareto plot
# ---------------------------------------------------------------------------


@register_plot("pareto")
class ParetoPlot(BasePlot):
    """Pareto chart of absolute effects with cumulative percentage line.

    Displays horizontal bars for the absolute value of each effect,
    sorted descending, with a cumulative-percentage overlay on a
    secondary y-axis.  Optionally adds Lenth ME and SME threshold lines.

    Data sources
    ------------
    Requires ``analysis_results`` with at least ``"effects"`` key.
    If ``"lenth_method"`` is also present (with ``ME`` and ``SME``),
    significance thresholds are drawn.
    """

    def to_spec(self) -> ChartSpec:
        """Build a Pareto ChartSpec.

        Returns
        -------
        ChartSpec
        """
        effects = self._get_effects()
        lenth = self._get_lenth()

        if not effects:
            return ChartSpec(title="Pareto Chart - no effects data")

        # Sort by absolute effect (descending)
        sorted_items = sorted(effects.items(), key=lambda kv: abs(kv[1]), reverse=True)
        names = [n for n, _ in sorted_items]
        abs_vals = [abs(v) for _, v in sorted_items]

        # Cumulative percentage
        total = sum(abs_vals)
        cum_pct = []
        running = 0.0
        for v in abs_vals:
            running += v
            cum_pct.append(100.0 * running / total if total > 0 else 0.0)

        # Bar colors: green for positive, red for negative
        bar_colors = [DOE_PALETTE["positive"] if v >= 0 else DOE_PALETTE["negative"] for _, v in sorted_items]

        # Per-bar error half-widths.  Source of truth (in priority order):
        # 1. ``effect_std_errors`` from a replicated-design fit, or
        # 2. Lenth's PSE applied uniformly to every effect for an
        #    unreplicated design.
        error_bars = self._effect_error_bars(names)

        # --- Layers ---
        bar_data = [{"name": n, "abs_effect": v} for n, v in zip(names, abs_vals)]  # noqa: B905
        bar_style: dict[str, object] = {"colors": bar_colors}
        if error_bars is not None:
            bar_style["error_y"] = error_bars
        bar_layer = LayerSpec(
            mark=MarkType.bar,
            data=bar_data,
            x=Encoding(field="name", scale=ScaleType.category),
            y=Encoding(field="abs_effect", title="|Effect|"),
            name="Absolute Effect",
            style=bar_style,
        )

        cum_data = [{"name": n, "cum_pct": p} for n, p in zip(names, cum_pct)]  # noqa: B905
        cum_layer = LayerSpec(
            mark=MarkType.line,
            data=cum_data,
            x=Encoding(field="name", scale=ScaleType.category),
            y=Encoding(field="cum_pct", title="Cumulative %"),
            name="Cumulative %",
            color=DOE_PALETTE["cumulative"],
            style={"secondary_y": True, "show_points": True},
        )

        # --- Annotations ---
        annotations: list[Annotation] = []
        if lenth and self.highlight_significant:
            me, sme, suffix, _recomputed = _lenth_margins(lenth, self.confidence_level)
            alpha = round(1.0 - self.confidence_level, 10)
            if me is not None:
                annotations.append(significance_threshold(me, alpha=alpha, name="ME", label=f"ME{suffix}"))
            if sme is not None:
                annotations.append(significance_threshold(sme, alpha=alpha, name="SME", label=f"SME{suffix}"))
                # Override SME color to red
                annotations[-1].style["color"] = DOE_PALETTE["threshold_sme"]

        panel = PanelSpec(
            layers=[bar_layer, cum_layer],
            annotations=annotations,
            title="Pareto Chart of Effects",
            x_title="Effect",
            y_title="|Effect|",
            secondary_y=True,
            secondary_y_title="Cumulative %",
        )

        return ChartSpec(
            panels=[panel],
            title="Pareto Chart of Effects",
            plot_type="pareto",
        )

    def _effect_error_bars(self, names: list[str]) -> list[float] | None:
        """Resolve per-effect error-bar half-widths for the Pareto plot.

        Parameters
        ----------
        names : list[str]
            Term names in display order.

        Returns
        -------
        list[float] or None
            One non-negative half-width per term, or ``None`` if no
            error information is available.
        """
        std_errors = self.analysis_results.get("effect_std_errors")
        if isinstance(std_errors, dict) and std_errors:
            resolved = [std_errors.get(n) for n in names]
            if any(v is not None for v in resolved):
                return [abs(float(v)) if v is not None else 0.0 for v in resolved]

        lenth = self._get_lenth()
        pse = lenth.get("PSE") if lenth else None
        if pse is not None:
            return [abs(float(pse))] * len(names)

        return None


# ---------------------------------------------------------------------------
# Half-normal plot
# ---------------------------------------------------------------------------


def _noise_slope(lenth: dict[str, Any] | None, effects: list[float]) -> float:
    """Return the slope of the line that inactive effects fall along: Lenth's pseudo standard error.

    An effect that is noise alone is a normal draw with the effects' standard error. Against
    normal quantiles, or its size against half-normal ones, such effects lie along a line
    through the origin with that standard error as its slope. The analysis's PSE is used when
    the plot has it, else the PSE of the effects drawn.
    """
    if lenth and lenth.get("PSE"):
        return float(lenth["PSE"])
    sizes = np.abs(np.asarray(effects, dtype=float))
    return float(_pseudo_standard_error(sizes[None, :])[0]) if len(sizes) else 0.0


@register_plot("half_normal")
class HalfNormalPlot(BasePlot):
    """Half-normal probability plot of absolute effects.

    Plots ordered absolute effects against half-normal quantiles.
    The reference line leaves the origin with Lenth's pseudo standard error as
    its slope: the line that effects of noise alone fall along. Significant
    effects lie far above it, and are named beside their markers.

    Data sources
    ------------
    Requires ``analysis_results`` with ``"effects"`` key.  Uses
    ``"lenth_method"`` for the ME/SME threshold if available.
    """

    def to_spec(self) -> ChartSpec:
        """Build a half-normal ChartSpec.

        Returns
        -------
        ChartSpec
        """
        effects = self._get_effects()
        lenth = self._get_lenth()

        if not effects:
            return ChartSpec(title="Half-Normal Plot - no effects data")

        abs_effects = {n: abs(v) for n, v in effects.items()}
        sorted_items = sorted(abs_effects.items(), key=lambda kv: kv[1])
        names = [n for n, _ in sorted_items]
        abs_vals = [v for _, v in sorted_items]

        n = len(abs_vals)
        # Half-normal quantiles: use probabilities (i - 0.5) / n
        probs = [(i + 0.5) / n for i in range(n)]
        quantiles = [float(stats.halfnorm.ppf(p)) for p in probs]

        # Determine significance for coloring
        significant_set: set[str] = set()
        me, _sme, suffix, recomputed = (
            _lenth_margins(lenth, self.confidence_level) if lenth else (None, None, "", False)
        )
        if lenth and self.highlight_significant:
            for item in lenth.get("effects", []):
                active = abs(item["effect"]) > me if recomputed and me is not None else item.get("active_ME", False)
                if active:
                    significant_set.add(item["term"])

        point_colors = [DOE_PALETTE["negative"] if n in significant_set else DOE_PALETTE["primary"] for n in names]

        # --- Layers ---
        scatter_data = [
            {"quantile": q, "abs_effect": v, "name": name}
            for q, v, name in zip(quantiles, abs_vals, names)  # noqa: B905
        ]
        scatter_layer = LayerSpec(
            mark=MarkType.scatter,
            data=scatter_data,
            x=Encoding(field="quantile", title="Half-Normal Quantile"),
            y=Encoding(field="abs_effect", title="|Effect|"),
            name="Effects",
            style={"colors": point_colors, "size": 10},
        )

        # The line the inactive effects fall along: through the origin, with the effects' standard error as its slope.
        line_q = [0.0, quantiles[-1] * 1.1]
        line_v = [0.0, _noise_slope(lenth, abs_vals) * line_q[1]]

        ref_data = [
            {"quantile": q, "abs_effect": v}
            for q, v in zip(line_q, line_v)  # noqa: B905
        ]
        ref_layer = LayerSpec(
            mark=MarkType.line,
            data=ref_data,
            x=Encoding(field="quantile"),
            y=Encoding(field="abs_effect"),
            name="Reference",
            color=DOE_PALETTE["zero_line"],
            style={"dash": "dash"},
        )

        # Label layer for effect names
        label_data = [
            {"quantile": q, "abs_effect": v, "text": f"{name}  "}
            for q, v, name in zip(quantiles, abs_vals, names)  # noqa: B905
            if name in significant_set
        ]
        label_layer = LayerSpec(
            mark=MarkType.text,
            data=label_data,
            x=Encoding(field="quantile"),
            y=Encoding(field="abs_effect"),
            name="Labels",
            style={"size": 11, "position": "middle left", "show_legend": False},  # beside its marker, not on it
        )

        # --- Annotations ---
        annotations: list[Annotation] = []
        if lenth and self.highlight_significant and me is not None:
            alpha = round(1.0 - self.confidence_level, 10)
            annotations.append(significance_threshold(me, alpha=alpha, name="ME", label=f"ME{suffix}"))

        panel = PanelSpec(
            layers=[scatter_layer, ref_layer, label_layer],
            annotations=annotations,
            title="Half-Normal Plot of Effects",
            x_title="Half-Normal Quantile",
            y_title="|Effect|",
        )

        return ChartSpec(
            panels=[panel],
            title="Half-Normal Plot of Effects",
            plot_type="half_normal",
        )


# ---------------------------------------------------------------------------
# Daniel (normal QQ) plot
# ---------------------------------------------------------------------------


@register_plot("daniel")
class DanielPlot(BasePlot):
    """Daniel plot: normal Q-Q plot of effects.

    Non-zero (significant) effects deviate from the straight line
    through the origin, whose slope is Lenth's pseudo standard error.
    This is the full-normal variant of the half-normal plot.

    Data sources
    ------------
    Requires ``analysis_results`` with ``"effects"`` key.
    """

    def to_spec(self) -> ChartSpec:
        """Build a Daniel plot ChartSpec.

        Returns
        -------
        ChartSpec
        """
        effects = self._get_effects()
        lenth = self._get_lenth()

        if not effects:
            return ChartSpec(title="Daniel Plot - no effects data")

        sorted_items = sorted(effects.items(), key=lambda kv: kv[1])
        names = [n for n, _ in sorted_items]
        vals = [v for _, v in sorted_items]

        n = len(vals)
        probs = [(i + 0.5) / n for i in range(n)]
        quantiles = [float(stats.norm.ppf(p)) for p in probs]

        # Determine significance for coloring
        significant_set: set[str] = set()
        if lenth and self.highlight_significant:
            for item in lenth.get("effects", []):
                if item.get("active_ME", False):
                    significant_set.add(item["term"])

        point_colors = [
            DOE_PALETTE["negative"] if name in significant_set else DOE_PALETTE["primary"] for name in names
        ]

        # --- Layers ---
        scatter_data = [
            {"quantile": q, "effect": v, "name": name}
            for q, v, name in zip(quantiles, vals, names)  # noqa: B905
        ]
        scatter_layer = LayerSpec(
            mark=MarkType.scatter,
            data=scatter_data,
            x=Encoding(field="quantile", title="Normal Quantile"),
            y=Encoding(field="effect", title="Effect"),
            name="Effects",
            style={"colors": point_colors, "size": 10},
        )

        # The line the inactive effects fall along: through the origin, with the effects' standard error as its
        # slope. A least-squares line through every point is pulled toward the active effects it should set apart.
        reach = 1.1 * max(abs(quantiles[0]), abs(quantiles[-1]), 1.0)
        slope = _noise_slope(lenth, vals)
        line_q = [-reach, reach]
        line_v = [-slope * reach, slope * reach]

        ref_data = [{"quantile": q, "effect": v} for q, v in zip(line_q, line_v)]  # noqa: B905
        ref_layer = LayerSpec(
            mark=MarkType.line,
            data=ref_data,
            x=Encoding(field="quantile"),
            y=Encoding(field="effect"),
            name="Reference Line",
            color=DOE_PALETTE["zero_line"],
            style={"dash": "dash"},
        )

        # Labels for significant effects, each beside its marker and toward the middle of the plot: left of a
        # positive effect, right of a negative one.
        labelled = [(q, v, name) for q, v, name in zip(quantiles, vals, names, strict=True) if name in significant_set]
        label_layer = LayerSpec(
            mark=MarkType.text,
            data=[
                {"quantile": q, "effect": v, "text": f"{name}  " if v > 0 else f"  {name}"} for q, v, name in labelled
            ],
            x=Encoding(field="quantile"),
            y=Encoding(field="effect"),
            name="Labels",
            style={
                "size": 11,
                "position": ["middle left" if v > 0 else "middle right" for _, v, _ in labelled],
                "show_legend": False,
            },
        )

        panel = PanelSpec(
            layers=[scatter_layer, ref_layer, label_layer],
            title="Daniel Plot (Normal Q-Q of Effects)",
            x_title="Normal Quantile",
            y_title="Effect",
        )

        return ChartSpec(
            panels=[panel],
            title="Daniel Plot (Normal Q-Q of Effects)",
            plot_type="daniel",
        )


# ---------------------------------------------------------------------------
# Reference distribution for a set of averages (Box, Hunter and Hunter)
# ---------------------------------------------------------------------------


@register_plot("reference_distribution")
class ReferenceDistributionPlot(BasePlot):
    r"""The averages of a factor's levels under the t distribution they would scatter about by chance.

    Box, Hunter and Hunter (1978, sections 6.4 and 8D) draw the averages as a dot plot and slide
    under it a t distribution on the residual degrees of freedom, scaled by ``reference_scale``
    (:math:`s/\sqrt{n}` for *n* runs a level). Averages that cannot all sit under it at once are
    unlikely to differ by chance alone. The plot centers the distribution at the mean of the
    averages; the reader slides it along the axis by eye.

    Data sources
    ------------
    Requires ``analysis_results`` from
    :func:`~process_improve.experiments.least_squares_means`: its ``means``,
    ``reference_scale`` and ``df``.
    """

    def to_spec(self) -> ChartSpec:
        """Build the reference-distribution ChartSpec.

        Returns
        -------
        ChartSpec
        """
        means = self.analysis_results.get("means") or []
        scale, df = self.analysis_results.get("reference_scale"), self.analysis_results.get("df")
        if not means or scale is None or df is None or not scale > 0 or not df > 0:
            return ChartSpec(title="Reference Distribution - no least-squares means")

        values = [float(row["mean"]) for row in means]
        centre = sum(values) / len(values)
        reach = max(4.0 * scale, *(abs(v - centre) + scale for v in values))
        grid = [centre - reach + 2 * reach * i / 200 for i in range(201)]
        density = [float(stats.t.pdf((x - centre) / scale, df) / scale) for x in grid]

        dots = [{"mean": v, "height": 0.0, "text": str(row["level"])} for v, row in zip(values, means, strict=True)]
        x_title = self.response_column or "Average"
        layers = [
            LayerSpec(
                mark=MarkType.line,
                data=[{"mean": x, "height": h} for x, h in zip(grid, density, strict=True)],
                x=Encoding(field="mean", title=x_title),
                y=Encoding(field="height", title="Density"),
                name=f"t on {df:g} df, scale {scale:.3g}",
                color=DOE_PALETTE["zero_line"],
            ),
            LayerSpec(
                mark=MarkType.scatter,
                data=dots,
                x=Encoding(field="mean"),
                y=Encoding(field="height"),
                name="Averages",
                style={"size": 10, "hover_field": "text"},
            ),
            LayerSpec(
                mark=MarkType.text,
                data=dots,
                x=Encoding(field="mean"),
                y=Encoding(field="height"),
                name="Levels",
                style={"size": 11},
            ),
        ]
        title = "Averages and their Reference Distribution"
        panel = PanelSpec(layers=layers, title=title, x_title=x_title, y_title="Density")
        return ChartSpec(panels=[panel], title=title, plot_type="reference_distribution")
