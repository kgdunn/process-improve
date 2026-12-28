"""Significance plots: Pareto, half-normal, Daniel (normal QQ), and the reference distribution of averages.

The first three help identify which effects are statistically significant in
unreplicated or replicated factorial experiments.  They consume the
``effects`` and/or ``lenth_method`` keys from
:func:`~process_improve.experiments.analysis.analyze_experiment`. The reference
distribution judges a factor's averages, from
:func:`~process_improve.experiments.least_squares_means`.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from scipy import integrate, optimize, special, stats

from process_improve.experiments._analyses.lenth import _pseudo_standard_error, lenth_margins
from process_improve.experiments.effect_estimates import _plotting_positions
from process_improve.experiments.visualization.plots.design_quality import _pretty_term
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


def _lenth_margins(lenth: dict[str, Any], confidence_level: float) -> tuple[float | None, float | None, float]:
    """Return Lenth's ME and SME at ``alpha = 1 - confidence_level``, and the level they are at.

    ``analyze_experiment`` reports the margins at its ``significance_level`` (0.05 unless
    asked otherwise). At another level they are recomputed from the pseudo standard error
    and the number of effects, by the analysis's own function
    (:func:`~process_improve.experiments._analyses.lenth.lenth_margins`). Without a PSE the
    reported margins are drawn, at the level they were computed at; so are margins the analysis
    simulated (``margins="simulated"``), which no t quantile rebuilds.
    """
    alpha = round(1.0 - confidence_level, 10)
    analysis_alpha = float(lenth.get("significance_level", lenth.get("alpha", _LENTH_ANALYSIS_ALPHA)))
    pse = lenth.get("PSE")
    m = len(lenth.get("effects", []))
    if abs(alpha - analysis_alpha) < 1e-12 or not pse or m == 0 or lenth.get("margins") == "simulated":
        return lenth.get("ME"), lenth.get("SME"), analysis_alpha
    me, sme = lenth_margins(pse, m, alpha)
    return me, sme, alpha


#: What each of Lenth's margins judges, as its line on a chart says it.
_JUDGES = {"ME": "one effect", "SME": "all effects"}


class _Judged(NamedTuple):
    """The effects a chart of Lenth's method judges: its margins, their rule and level, and the terms beyond the first.

    ``differs`` holds each effect that the margin of error and the analysis's own p-value judge differently at this
    level. The margin is Lenth's, a t quantile on a third as many degrees of freedom as there are effects, and the
    p-value is simulated: for 15 effects the margin is 2.57 pseudo standard errors, where 5% of the simulated ratios
    are beyond 2.16.
    """

    me: float | None
    sme: float | None
    alpha: float
    rule: str
    active: list[str]
    differs: list[dict[str, Any]]

    def line(self, name: str, at: float) -> Annotation:
        """Return the line of a margin, ``"ME"`` or ``"SME"``, whose label says what it judges, by which rule."""
        label = f"{'-' if at < 0 else ''}{name}, {_JUDGES[name]} ({self.rule}, α={self.alpha:g})"  # noqa: RUF001
        return significance_threshold(at, alpha=self.alpha, label=label)

    def titled(self, title: str) -> str:
        """Return a chart's title, with the effects that the margin and the p-value judge differently, if any."""
        if not self.differs:
            return title
        names = ", ".join(_pretty_term(entry["term"]) for entry in self.differs[:3])
        names += f" and {len(self.differs) - 3} more" if len(self.differs) > 3 else ""
        return f"{title} (ME and the simulated p-value disagree on {names})"

    @property
    def metadata(self) -> dict[str, Any]:
        """The judgement as numbers, for the chart's metadata."""
        return {
            "lenth": {
                "margin_of_error": self.me,
                "simultaneous_margin_of_error": self.sme,
                "alpha": self.alpha,
                "rule": self.rule,
                "beyond_margin_of_error": self.active,
                "p_value_disagrees": self.differs,
            }
        }


def _judged(lenth: dict[str, Any], effects: dict[str, float], confidence_level: float) -> _Judged | None:
    """Judge the effects drawn by Lenth's margin of error, the one rule of every chart of them; None without Lenth.

    An effect is active when its size is beyond the margin that the chart draws, so its color and its place beside
    the line cannot disagree. A result that gives no margin is read by its own ``active_ME``.
    """
    if not lenth:
        return None
    me, sme, alpha = _lenth_margins(lenth, confidence_level)
    entries = {str(entry["term"]): entry for entry in lenth.get("effects", [])}
    if me is None:
        active = [term for term in effects if entries.get(term, {}).get("active_ME")]
    else:
        active = [term for term, effect in effects.items() if abs(effect) > me]
    p_values = {term: entries.get(term, {}).get("p_value") for term in effects}
    differs = [
        {"term": term, "p_value": p, "beyond_margin_of_error": term in active}
        for term, p in p_values.items()
        if me is not None and p is not None and (p < alpha) != (term in active)
    ]
    rule = "simulated" if lenth.get("margins") == "simulated" else "Lenth's t"
    return _Judged(me, sme, alpha, rule, active, differs)


# ---------------------------------------------------------------------------
# Pareto plot
# ---------------------------------------------------------------------------


def _simultaneous_limit(n_terms: int, df: int | None, alpha: float) -> float:
    """Return the limit that the largest of ``n_terms`` t ratios is beyond with probability ``alpha``, by chance.

    The ratios share one estimate of sigma, on ``df`` degrees of freedom. Call ``s`` that estimate
    over the true sigma, so that ``df * s**2`` is chi-squared. Given ``s``, a ratio is inside the
    limit when its standard normal numerator is inside ``limit * s``, and uncorrelated estimates
    are all inside with probability ``(2 * Phi(limit * s) - 1) ** n_terms``. The average of that
    over ``s`` is set to ``1 - alpha``. This is the studentized maximum modulus, so the limit is
    exact for an orthogonal design. Correlated estimates are all inside with a probability that is
    no lower (Sidak, 1967), so the limit then errs on the side of fewer false alarms. It is never
    beyond Bonferroni's limit, and well inside it with few degrees of freedom: 5.4 against 6.6
    for 7 terms on 3 degrees of freedom.

    With a known sigma (``df`` of None) the ratios are standard normal, and the limit is the
    normal quantile at ``(1 + (1 - alpha) ** (1 / n_terms)) / 2``.

    References
    ----------
    Sidak, Z. (1967). Rectangular confidence regions for the means of multivariate normal
    distributions. Journal of the American Statistical Association, 62, 626-633.
    """
    if df is None:
        return float(stats.norm.ppf((1 + (1 - alpha) ** (1 / n_terms)) / 2))
    alone = float(stats.t.ppf(1 - alpha / 2, df))
    if n_terms == 1:
        return alone
    low, high = np.sqrt(stats.chi2.ppf([1e-13, 1 - 1e-13], df) / df)  # all of s but a negligible part
    log_scale = np.log(2) + df / 2 * np.log(df / 2) - special.gammaln(df / 2)

    def shortfall(limit: float) -> float:
        def all_inside(s: float) -> float:
            density = np.exp(log_scale + special.xlogy(df - 1, s) - df * s * s / 2)
            return (2 * special.ndtr(limit * s) - 1) ** n_terms * density

        return integrate.quad(all_inside, low, high, epsabs=1e-12, epsrel=1e-10)[0] - (1 - alpha)

    bonferroni = float(stats.t.ppf(1 - alpha / (2 * n_terms), df))
    return float(optimize.brentq(shortfall, alone, bonferroni, xtol=1e-9))


def _is_positive(value: object) -> bool:
    """Whether a value is a finite number above zero."""
    return isinstance(value, (int, float)) and bool(np.isfinite(value)) and value > 0


@register_plot("pareto")
class ParetoPlot(BasePlot):
    """Pareto chart of a model's terms: a bar for each, from the largest to the smallest.

    A bar is green for a term that raises the response and red for one that lowers it, and
    the legend says so. The terms are ranked in one of two ways.

    - **By t ratio** (``rank_by="t"``): each effect over its standard error, which orders
      the terms by the evidence for them. Two limits are drawn at the plot's
      ``confidence_level``. A term beyond the *individual* limit is significant when it is
      the one term asked about. A term beyond the *simultaneous* limit is significant
      among all the terms drawn: with no real effect at all, the chance that one bar or more
      is beyond it is ``1 - confidence_level`` for an orthogonal design, and no more than
      that for any other. Both limits come from the t distribution on the fit's residual
      degrees of freedom, or from the normal distribution when the fit was given a sigma.
    - **By effect** (``rank_by="effect"``): the size of each effect, in the units of the
      response, with a line of the cumulative percentage of the sum of those sizes. It is not the
      percentage of the variation that the terms explain, which goes by the squares of the effects:
      effects of 6, -2 and 1 are 67, 89 and 100% of their sum, and 88, 98 and 100% of the sum of
      squares of an orthogonal two-level design. Lenth's two margins are drawn when
      ``analysis_results`` holds ``"lenth_method"`` (one for an effect asked about alone, one for all
      the effects at once), and each bar carries its standard error
      when there is one.

    The two orders differ when the terms' standard errors do, as a square's and a main
    effect's do in a response-surface or a definitive screening design: a large effect can
    then be weak evidence, and a small one strong.

    A block is not a factor: the analysis leaves the block contrasts out of the effects, so
    they are not drawn. The ANOVA table tests the blocks.

    Data sources
    ------------
    ``analysis_results`` with ``"effects"``, from
    :func:`~process_improve.experiments.analysis.analyze_experiment`. The t ratios also
    need ``"effect_std_errors"``, which a fit with residual degrees of freedom, or with a
    sigma or an error given, returns beside the effects. The limits are t on the degrees of freedom
    of that error, or normal for a sigma.

    Parameters
    ----------
    rank_by : {"t", "effect"} or None
        What the bars show and are ranked by. By default ``"t"`` when the fit has a standard
        error for every effect and ``analysis_results`` holds no ``"lenth_method"``, else
        ``"effect"``.
    **kwargs
        The options every plot takes; see
        :func:`~process_improve.experiments.visualization.visualize_doe`.

    Raises
    ------
    ValueError
        If ``rank_by`` is not one of its values, or is ``"t"`` for a fit that has no standard
        error for each effect.
    """

    def __init__(self, *, rank_by: str | None = None, **kwargs: Any) -> None:  # noqa: ANN401
        super().__init__(**kwargs)
        if rank_by not in (None, "t", "effect"):
            raise ValueError(f"rank_by must be 't', 'effect' or None, got {rank_by!r}.")
        self.rank_by = rank_by

    def to_spec(self) -> ChartSpec:
        """Build a Pareto ChartSpec.

        Returns
        -------
        ChartSpec
        """
        if not self._get_effects():
            return ChartSpec(title="Pareto Chart - no effects data")
        t_ratios = self._t_ratios()
        if self.rank_by == "t" and t_ratios is None:
            raise ValueError(
                "rank_by='t' needs a standard error for each effect: fit a model that leaves residual degrees "
                "of freedom, or give analyze_experiment a sigma or an error. Without one, rank_by='effect' draws "
                "the effects, with Lenth's margins when the analysis has 'lenth_method'."
            )
        wanted = self.rank_by or ("effect" if self._get_lenth() else "t")
        if t_ratios is None or wanted == "effect":
            return self._effect_chart()
        return self._t_chart(t_ratios)

    def _t_ratios(self) -> dict[str, float] | None:
        """Each of the fit's effects over its standard error, or None unless every effect has one."""
        effects = self.analysis_results.get("effects") or {}
        errors = self.analysis_results.get("effect_std_errors") or {}
        if not effects or not all(_is_positive(errors.get(term)) for term in effects):
            return None
        return {term: float(effect) / float(errors[term]) for term, effect in effects.items()}

    def _t_chart(self, t_ratios: dict[str, float]) -> ChartSpec:
        """Bars of the size of each t ratio, with the individual and the simultaneous limit."""
        ranked = sorted(t_ratios, key=lambda term: abs(t_ratios[term]), reverse=True)
        effects, errors = self.analysis_results["effects"], self.analysis_results["effect_std_errors"]
        summary = self.analysis_results.get("model_summary") or {}
        # A sigma that was given is known: the ratios are then standard normal. Else they are t on the degrees of
        # freedom of the error the standard errors used: an error given to the analysis (#789 B11), or the residual.
        known_sigma = summary.get("prior_sigma") is not None
        error_df = summary.get("error_df")
        df = None if known_sigma else (error_df if error_df is not None else summary.get("df_residual"))
        alpha = round(1.0 - self.confidence_level, 10)
        metadata: dict[str, Any] = {
            "ranked_by": "t",
            "terms": [
                {"term": term, "effect": float(effects[term]), "std_error": float(errors[term]), "t": t_ratios[term]}
                for term in ranked
            ],
        }
        annotations: list[Annotation] = []
        if known_sigma or _is_positive(df):  # else the fit does not say what the ratios are judged against
            alone = stats.norm.ppf(1 - alpha / 2) if df is None else stats.t.ppf(1 - alpha / 2, df)
            limits = {"individual": float(alone), "simultaneous": _simultaneous_limit(len(ranked), df, alpha)}
            metadata["limits"] = {**limits, "alpha": alpha, "df_residual": df}
            if self.highlight_significant:
                for (name, limit), color in zip(limits.items(), ("threshold_me", "threshold_sme"), strict=True):
                    label = f"{name.capitalize()} limit (α={alpha:g})"  # noqa: RUF001
                    annotations.append(significance_threshold(limit, alpha=alpha, label=label))
                    annotations[-1].style["color"] = DOE_PALETTE[color]
        y = Encoding(field="abs_t", title="|Effect| / standard error")
        layers = _sign_layers(ranked, [abs(t_ratios[term]) for term in ranked], [effects[term] for term in ranked], y)
        return _pareto_spec(layers, annotations, "Pareto Chart of Standardized Effects", metadata)

    def _effect_chart(self) -> ChartSpec:
        """Bars of the size of each effect, with the cumulative percentage and Lenth's margins."""
        effects = self._get_effects()
        ranked = sorted(effects, key=lambda term: abs(effects[term]), reverse=True)
        sizes = [abs(float(effects[term])) for term in ranked]
        total = sum(sizes)
        cumulative = [100.0 * value / total if total > 0 else 0.0 for value in np.cumsum(sizes)]

        # A bar's error is its effect's standard error, from a fit with one, else Lenth's pseudo standard error.
        y = Encoding(field="abs_effect", title="|Effect|")
        layers = _sign_layers(ranked, sizes, [effects[term] for term in ranked], y, self._effect_error_bars(ranked))
        layers.append(
            LayerSpec(
                mark=MarkType.line,
                data=[
                    {"name": _pretty_term(term), "cum_pct": pct} for term, pct in zip(ranked, cumulative, strict=True)
                ],
                x=Encoding(field="name", scale=ScaleType.category),
                y=Encoding(field="cum_pct", title=_CUMULATIVE),
                name=_CUMULATIVE,
                color=DOE_PALETTE["cumulative"],
                style={"secondary_y": True, "show_points": True},
            )
        )

        annotations: list[Annotation] = []
        title = "Pareto Chart of Effects"
        metadata: dict[str, Any] = {
            "ranked_by": "effect",
            "terms": [{"term": term, "effect": float(effects[term])} for term in ranked],
        }
        judged = _judged(self._get_lenth(), effects, self.confidence_level) if self.highlight_significant else None
        if judged:
            if judged.me is not None:
                annotations.append(judged.line("ME", judged.me))
            if judged.sme is not None:
                annotations.append(judged.line("SME", judged.sme))
                annotations[-1].style["color"] = DOE_PALETTE["threshold_sme"]
            title, metadata = judged.titled(title), metadata | judged.metadata
        return _pareto_spec(layers, annotations, title, metadata, cumulative=True)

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


#: What the line of the effect chart is a percentage of. It is not a fraction of the variation: effects do not add.
_CUMULATIVE = "Cumulative % of the sum of |effects|"

#: The legend's name for the bars of each sign, and the palette's color for them.
_SIGNS = {True: ("Positive effect", "positive"), False: ("Negative effect", "negative")}


def _sign_layers(
    terms: list[str], sizes: list[float], effects: list[float], y: Encoding, errors: list[float] | None = None
) -> list[LayerSpec]:
    """One bar layer for each sign among the effects, so that the legend names both colors.

    Each layer has a row for every term, in the order given, with no bar where the term has the
    other sign: the two layers then share one axis of terms, and are drawn one over the other.
    """
    layers = []
    for positive, (name, color) in _SIGNS.items():
        mine = [(effect >= 0) == positive for effect in effects]
        if not any(mine):
            continue
        style: dict[str, object] = {}
        if errors is not None:
            style["error_y"] = [error if own else None for error, own in zip(errors, mine, strict=True)]
        rows = [
            {"name": _pretty_term(term), y.field: size if own else None}
            for term, size, own in zip(terms, sizes, mine, strict=True)
        ]
        layers.append(
            LayerSpec(
                mark=MarkType.bar,
                data=rows,
                x=Encoding(field="name", scale=ScaleType.category),
                y=y,
                name=name,
                color=DOE_PALETTE[color],
                style=style,
            )
        )
    return layers


def _pareto_spec(
    layers: list[LayerSpec],
    annotations: list[Annotation],
    title: str,
    metadata: dict[str, Any],
    *,
    cumulative: bool = False,
) -> ChartSpec:
    """Put the layers of a Pareto chart in a panel that is wide enough to name every term."""
    n_terms = len(layers[0].data)
    panel = PanelSpec(
        layers=layers,
        annotations=annotations,
        title=title,
        x_title="Term",
        y_title=layers[0].y.title if layers[0].y else "",
        secondary_y=cumulative,
        secondary_y_title=_CUMULATIVE if cumulative else "",
        width=max(700, 150 + 26 * n_terms),
        height=540,
        # The two signs' bars share each term's place; every term is named, and the margin grows to fit its name.
        backend_hints={"bar_mode": "overlay", "label_every_category": "x"},
    )
    return ChartSpec(panels=[panel], title=title, plot_type="pareto", metadata=metadata)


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

    Plots ordered absolute effects against half-normal quantiles, the ``i``-th smallest of
    ``n`` at the probability ``(i - 1/2) / n``.
    The reference line leaves the origin with Lenth's pseudo standard error as
    its slope: the line that effects of noise alone fall along. Significant
    effects lie far above it, and are named beside their markers: those beyond
    Lenth's margin of error at the plot's ``confidence_level``.

    Data sources
    ------------
    Requires ``analysis_results`` with ``"effects"`` key.  Uses
    ``"lenth_method"`` for the margin of error if available. That margin is Lenth's t quantile, or
    a simulated one where the analysis says so, and the line's label says which; it is wider than
    the simulated distribution behind the analysis's ``p_value``. An effect between the two is
    named in the title and in ``metadata["lenth"]["p_value_disagrees"]``.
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

        quantiles = stats.halfnorm.ppf(_plotting_positions(len(abs_vals))).tolist()

        judged = _judged(lenth, effects, self.confidence_level) if self.highlight_significant else None
        significant_set = set(judged.active) if judged else set()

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
        annotations = [judged.line("ME", judged.me)] if judged and judged.me is not None else []
        title = "Half-Normal Plot of Effects"
        title = judged.titled(title) if judged else title

        panel = PanelSpec(
            layers=[scatter_layer, ref_layer, label_layer],
            annotations=annotations,
            title=title,
            x_title="Half-Normal Quantile",
            y_title="|Effect|",
        )

        return ChartSpec(
            panels=[panel],
            title=title,
            plot_type="half_normal",
            metadata=judged.metadata if judged else {},
        )


# ---------------------------------------------------------------------------
# Daniel (normal QQ) plot
# ---------------------------------------------------------------------------


@register_plot("daniel")
class DanielPlot(BasePlot):
    """Daniel plot: normal Q-Q plot of effects.

    Non-zero (significant) effects deviate from the straight line
    through the origin, whose slope is Lenth's pseudo standard error.
    The ``i``-th smallest of ``n`` effects is at the probability ``(i - 1/2) / n``.
    This is the full-normal variant of the half-normal plot: it colors and names the same
    effects, those beyond Lenth's margin of error at the plot's ``confidence_level``, and draws
    that margin on each side of zero.

    Data sources
    ------------
    Requires ``analysis_results`` with ``"effects"`` key.  Uses
    ``"lenth_method"`` for the margin if available, by the half-normal plot's rule.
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

        quantiles = stats.norm.ppf(_plotting_positions(len(vals))).tolist()

        judged = _judged(lenth, effects, self.confidence_level) if self.highlight_significant else None
        significant_set = set(judged.active) if judged else set()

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

        # The half-normal plot's margin, on each side of zero.
        annotations = (
            [judged.line("ME", judged.me), judged.line("ME", -judged.me)] if judged and judged.me is not None else []
        )
        title = "Daniel Plot (Normal Q-Q of Effects)"
        title = judged.titled(title) if judged else title

        panel = PanelSpec(
            layers=[scatter_layer, ref_layer, label_layer],
            annotations=annotations,
            title=title,
            x_title="Normal Quantile",
            y_title="Effect",
        )

        return ChartSpec(
            panels=[panel],
            title=title,
            plot_type="daniel",
            metadata=judged.metadata if judged else {},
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
