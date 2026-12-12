"""Factor-effect plots: main effects, interaction, perturbation, and the prediction profiler.

These plots show how each factor (and factor pairs) affect the response.
They operate on raw design data or analysis results.
"""

from __future__ import annotations

import itertools
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from process_improve.experiments._desirability import individual_desirability, overall_desirability
from process_improve.experiments.designs_utils import RESERVED_COLUMN_NAMES
from process_improve.experiments.visualization.plots.design_quality import _BLOCK_CONTRAST
from process_improve.experiments.visualization.plots.optimization_plots import _asked, _resolve_goal_bounds
from process_improve.experiments.visualization.plots.registry import BasePlot, register_plot
from process_improve.experiments.visualization.plots.surfaces import (
    _build_coef_map,
    _evaluate_model,
    _extent,
    _factor_range,
)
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

    The average at a factor's middle level holds whatever the other factors' squares and
    interactions are in those runs. Where they differ between its levels, as in a definitive
    screening design or a central composite design, a bend in the line need not be this factor's
    own curvature: the panel's title is marked with an asterisk, and the chart's title says why.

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

        # The factors, without the response, which is among the columns found when it was not named, and without
        # the columns a design carries beside its factors (its run order, its blocks).
        found = [
            f
            for f in self._get_factor_names() or df.columns
            if f in df.columns and f != response and f not in RESERVED_COLUMN_NAMES
        ]
        factors = [f for f in self.factors_to_plot or found if f in df.columns and f != response]
        # Only the runs with a result are averaged, so only they say what the averages hold. A coded -0.0 is the
        # level 0, not a level of its own.
        observed = df[df[response].notna()].copy()
        for f in factors:
            observed[f] = observed[f].mask(observed[f] == 0, 0)
        # The terms another factor's average may hold: those of the factors named, which may leave out a response.
        terms = _second_order_terms(observed, self.factors_to_plot or found)
        grand_mean = float(observed[response].mean())
        panels = [
            self._factor_panel(
                observed, factor, response, i, grand_mean, [t for key, t in terms.items() if factor not in key]
            )
            for i, factor in enumerate(factors)
        ]
        marked = any(panel.title.endswith(_MIDDLE_MARK) for panel in panels)
        if len(panels) > 1:  # each panel's title names its factor: an axis title under it would say it again
            for panel in panels:
                panel.x_title = ""
        return ChartSpec(
            panels=panels,
            title=f"Main Effects Plot ({_MIDDLE_NOTE})" if marked else "Main Effects Plot",
            plot_type="main_effects",
            layout="grid" if len(panels) > 1 else "single",
            columns=min(len(panels), 4) or 1,
        )

    def _factor_panel(
        self, df: pd.DataFrame, factor: str, response: str, index: int, grand_mean: float, terms: list[pd.Series]
    ) -> PanelSpec:
        """Return one factor's panel: its runs, the line through its averages, and the grand mean."""
        runs = df[[factor, response]].dropna().sort_values(factor, kind="stable")
        levels = list(dict.fromkeys(runs[factor]))  # sorted, so the runs reach the categories in level order
        averages = runs.groupby(factor, sort=True)[response].mean()
        label = self.factor_labels.get(factor, factor)
        title = label
        if len(levels) > 2 and _middle_holds_terms(df[factor], terms):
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


#: The mark on the title of a factor whose middle average holds other factors' curvature, and what it says.
_MIDDLE_MARK = " *"
_MIDDLE_NOTE = "* the middle average holds other factors' squares or interactions: a bend need not be the factor's own"


def _second_order_terms(df: pd.DataFrame, factors: list[str]) -> dict[tuple[str, ...], pd.Series]:
    """Return the second-order terms of the numeric factors, coded to -1 to +1 by their ranges, by their factors.

    A factor with three or more levels has its square; every pair of factors has its product.
    """
    numeric = df[[f for f in factors if f in df.columns]].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.loc[:, (numeric.max() > numeric.min()) & numeric.notna().all()]
    low, high = numeric.min(), numeric.max()
    coded = (numeric - (low + high) / 2) / ((high - low) / 2)
    terms: dict[tuple[str, ...], pd.Series] = {(f,): coded[f] ** 2 for f in coded if numeric[f].nunique() > 2}
    terms.update({(a, b): coded[a] * coded[b] for a, b in itertools.combinations(coded, 2)})
    return terms


def _middle_holds_terms(levels: pd.Series, terms: list[pd.Series]) -> bool:
    """Say whether the average of another factors' square or interaction differs between this factor's levels.

    Then the average at each level holds a different amount of that term, and the line through
    the averages bends where this factor may have no curvature of its own.
    """
    if not terms:
        return False
    by_level = pd.concat(terms, axis=1, ignore_index=True).groupby(levels.to_numpy()).mean()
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


# ---------------------------------------------------------------------------
# Prediction profiler
# ---------------------------------------------------------------------------

#: The settings along a numeric factor's trace.
_PROFILE_POINTS = 41


@register_plot("profiler")
class ProfilerPlot(BasePlot):
    """Prediction profiler: the fitted model along each factor through one point, with its confidence band.

    A panel for each factor sweeps that factor while every other factor stays at the point: its
    ``hold_values`` entry (coded, or a label for a factor of labels), else the best setting of an
    optimizer's result, else the center, or a factor of labels' first level. The solid line is the
    prediction, and the dashed lines bound the confidence interval of the mean response at
    ``confidence_level``, worked from the fit's unscaled covariance and residual mean square (or its
    known ``prior_sigma``, or the ``error_variance`` it was given); a fit that holds none, or has no
    degrees of freedom for its error, has no band. The point is marked on every panel, and each
    trace passes through its prediction, which the response's axis title gives. A response's
    panels share its axis, so the slopes compare.

    A numeric factor is swept across the runs in ``design_data``, coded (see ``extent``), and its
    axis is in its own units when ``analysis_results["factor_coding"]`` or the ``region`` gives its
    range, else in coded units. A factor of labels is a point at each level: its two labels from
    ``factor_coding``, or its three or more levels from the terms and ``design_data``. A blocked
    fit is profiled at the average block. A fit in actual units, or of a mixture, is refused.

    Data sources
    ------------
    ``analysis_results`` is the result of ``analyze_experiment(..., analysis_type="coefficients")``,
    or of ``optimize_responses(..., method="desirability")``: then a row of panels for each response,
    through the best settings it found, and a last row of the composite desirability along each
    trace. A response's band needs the model passed to the optimizer to hold its covariance, as an
    ``analyze_experiment`` result does. ``metadata`` holds the point in coded units (a label for a
    factor of labels), and each response's prediction there with its confidence interval.
    """

    def to_spec(self) -> ChartSpec:
        """Build a profiler ChartSpec: a panel for each factor and response.

        Returns
        -------
        ChartSpec

        Raises
        ------
        ValueError
            If the fit is in actual units or of a mixture, a factor of three or more labels has no
            ``design_data`` to name its levels, or a ``hold_values`` entry of a factor of labels is
            not one of its levels.
        """
        responses, best = _asked(self, **self.analysis_results)
        if not responses:
            return ChartSpec(title="Prediction Profiler - no coefficients")
        _refuse_unprofiled(responses)
        names = list(self.analysis_results.get("factor_names") or self._get_factor_names())
        factors = self.factors_to_plot or names
        if not factors:
            return ChartSpec(title="Prediction Profiler - no factors")
        every = list(dict.fromkeys([*names, *factors]))  # the model needs a setting of each factor, plotted or not
        coding = {f: how for r in responses for f, how in (r.get("factor_coding") or {}).items()}
        coding |= self.analysis_results.get("factor_coding") or {}
        terms = [entry["term"] for response in responses for entry in response.get("coefficients", [])]
        labels = {f: found for f in every if (found := self._levels(f, terms, coding))[0]}
        # An optimizer sets a factor of two labels at -1 or +1: its low or its high label.
        best = {f: labels[f][0][int(v > 0)] if f in labels and not isinstance(v, str) else v for f, v in best.items()}
        point = {f: labels[f][0][0] if f in labels else 0.0 for f in every} | best | self.hold_values
        for factor in every:
            named = labels.get(factor, ([], False))[0]
            if (point[factor] not in named) if named else isinstance(point[factor], str):
                wanted = f"one of {named}" if named else "a number, in coded units"
                raise ValueError(f"The factor {factor!r} is held at {point[factor]!r}; hold it at {wanted}.")
        traces = {f: self._trace(f, point, labels.get(f, ([], False))[0], coding) for f in factors}
        names = [_response_label(r, self.analysis_results.get("response_name")) for r in responses]
        profiles = [self._profile(r, n, traces, point, labels) for r, n in zip(responses, names, strict=True)]
        panels = [
            self._panel(f, traces[f], profile, row, column)
            for row, profile in enumerate(profiles)
            for column, f in enumerate(factors)
        ]
        if best and all("goal" in r for r in responses):
            desirability = _desirability_profile(responses, profiles, factors)
            panels += [
                self._panel(f, traces[f], desirability, len(profiles), column) for column, f in enumerate(factors)
            ]
        return ChartSpec(
            panels=panels,
            title="Prediction Profiler",
            plot_type="profiler",
            layout="grid",
            columns=len(factors),
            metadata={
                "point": point,
                "predicted": {p["name"]: p["at_point"] for p in profiles},
                "interval": {p["name"]: p["interval"] for p in profiles},
            },
        )

    def _levels(self, factor: str, terms: list[str], coding: dict[str, Any]) -> tuple[list[Any], bool]:
        """Return the levels of a factor of labels, in the order the analysis codes them ([] for a number).

        The second item is whether its terms are treatment contrasts. Two labels are in ``coding``,
        low then high. Three or more are sum contrasts ``A[S.x]``, a column for each level but the
        last, or, from an explicit formula, treatment contrasts ``A[T.x]``, a column for each but the
        first: the levels in the terms, and the one the runs show beside them.
        """
        how = coding.get(factor) or {}
        if isinstance(how.get("low"), str):
            return [how["low"], how["high"]], False
        found = [m.groups() for t in terms for m in re.finditer(rf"\b{re.escape(factor)}\[([ST])\.([^\]]+)\]", t)]
        named = list(dict.fromkeys(level for _, level in found))
        treatment = any(kind == "T" for kind, _ in found)
        shown = [r[factor] for r in self.design_data if pd.notna(r.get(factor))]
        if not named:
            return (sorted(set(shown), key=str) if any(isinstance(v, str) for v in shown) else []), False
        other = [level for level in dict.fromkeys(map(str, shown)) if level not in named]
        if len(other) != 1:
            raise ValueError(
                f"The factor {factor!r} has three or more levels, coded {named} and one more: pass design_data, "
                "whose runs name that level."
            )
        return ([other[0], *named] if treatment else [*named, other[0]]), treatment

    def _trace(self, factor: str, point: dict[str, Any], levels: list[Any], coding: dict[str, Any]) -> dict[str, Any]:
        """Return a factor's settings along its trace, and where its axis puts them and the point."""
        if levels:
            return {"settings": levels, "shown": [str(v) for v in levels], "at": str(point[factor]), "label": True}
        how = coding.get(factor)
        found = (float(how["low"]), float(how["high"])) if how else _factor_range(self, factor)
        centre, half = ((found[0] + found[1]) / 2, (found[1] - found[0]) / 2) if found else (0.0, 1.0)
        reach = max(_extent(self, factor), abs(float(point[factor])))
        settings = np.linspace(-reach, reach, _PROFILE_POINTS)
        return {
            "settings": settings.tolist(),
            "shown": (centre + half * settings).tolist(),
            "at": centre + half * float(point[factor]),
            "label": False,
        }

    def _profile(
        self,
        response: dict[str, Any],
        name: str,
        traces: dict[str, dict[str, Any]],
        point: dict[str, Any],
        labels: dict[str, tuple[list[Any], bool]],
    ) -> dict[str, Any]:
        """Return a response's prediction and confidence limits along each trace, and at the point."""
        from process_improve.experiments.optimization import _matrix_over, _new_run_scatter  # noqa: PLC0415

        # A blocked fit's contrasts are 0 at the average block, which the prediction is for.
        blocks = dict.fromkeys(
            (e["term"] for e in response.get("coefficients", []) if _BLOCK_CONTRAST.fullmatch(e["term"])), 0.0
        )

        def predict(settings: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
            """Return the prediction at each of some settings, and the half-width of its interval (or None)."""
            coded = _coded_settings(settings, labels)
            coded = coded.assign(**{term: 0.0 for term in blocks if term not in coded.columns})
            model = {**response, "factor_names": list(coded.columns)}
            matrix, coefficients = _matrix_over(model, coded, name)
            scatter = _new_run_scatter(model, matrix, new_run=False)
            if scatter is None:
                return matrix @ coefficients, None
            error, df = scatter
            return matrix @ coefficients, error * float(stats.t.ppf(0.5 + self.confidence_level / 2, df))

        along: dict[str, dict[str, Any]] = {}
        for factor, trace in traces.items():
            settings = pd.DataFrame([point] * len(trace["settings"])).assign(**{factor: trace["settings"]})
            predicted, half = predict(settings)
            along[factor] = {"predicted": predicted, "half": half}
        at_point, half = predict(pd.DataFrame([point]))
        interval = None if half is None else (float(at_point[0] - half[0]), float(at_point[0] + half[0]))
        return {"name": name, "along": along, "at_point": float(at_point[0]), "interval": interval}

    def _panel(self, factor: str, trace: dict[str, Any], profile: dict[str, Any], row: int, column: int) -> PanelSpec:
        """Return one factor's panel of one response (or of the desirability): its trace, band and point."""
        label = self.factor_labels.get(factor, factor)
        x = Encoding(field="x", title=label, scale=ScaleType.category if trace["label"] else ScaleType.linear)
        y = Encoding(field="y", title=profile["name"])
        along = profile["along"][factor]
        mark = MarkType.scatter if trace["label"] else MarkType.line
        line_style = {"size": 9} if trace["label"] else {"width": 2}
        color = FACTOR_COLORS[row % len(FACTOR_COLORS)]

        def layer(values: np.ndarray, name: str, style: dict[str, Any]) -> LayerSpec:
            """Return a layer of values along the trace, shown in the legend from the first panel only."""
            data = [{"x": s, "y": float(v)} for s, v in zip(trace["shown"], values, strict=True)]
            group = {"show_legend": row == 0 and column == 0, "legend_group": name}
            return LayerSpec(mark=mark, data=data, x=x, y=y, name=name, color=color, style={**group, **style})

        layers = [layer(along["predicted"], "Prediction", line_style)]
        if along["half"] is not None:
            limit = {"symbol": "line-ew-open", "size": 14} if trace["label"] else {"width": 1, "dash": "dash"}
            percent = f"{100 * self.confidence_level:g}% confidence interval"
            layers += [
                layer(along["predicted"] - along["half"], percent, limit),
                layer(along["predicted"] + along["half"], f"{percent} (upper)", {**limit, "show_legend": False}),
            ]
        layers.append(
            LayerSpec(
                mark=MarkType.scatter,
                data=[{"x": trace["at"], "y": profile["at_point"]}],
                x=x,
                y=y,
                name="The point",
                color="#ffffff",  # a white face and a dark edge, which read on the line beneath
                style={"size": 11, "edge_color": "#1a1a1a", "edge_width": 2, "show_legend": row == column == 0},
            )
        )
        return PanelSpec(
            layers=layers,
            title=label if row == 0 else "",
            x_title=label,
            y_title=f"{profile['name']} = {profile['at_point']:.4g}" if column == 0 else "",
            backend_hints={"share_y": f"row {row}"},
        )


def _coded_settings(settings: pd.DataFrame, labels: dict[str, tuple[list[Any], bool]]) -> pd.DataFrame:
    """Return settings as the model's columns: a factor of labels as the analysis codes it, a number as it is."""
    from process_improve.experiments.true_process import _label_columns  # noqa: PLC0415

    columns: dict[str, np.ndarray] = {}
    for factor in settings.columns:
        levels, treatment = labels.get(factor, ([], False))
        if treatment:  # an explicit formula's treatment contrasts: 1 at the level each names, else 0
            columns |= {f"{factor}[T.{level}]": (settings[factor] == level).to_numpy(float) for level in levels[1:]}
        elif levels:
            columns |= _label_columns(pd.Series(pd.Categorical(settings[factor], categories=levels), name=factor))
        else:
            columns[factor] = settings[factor].to_numpy(dtype=float)
    return pd.DataFrame(columns)


def _refuse_unprofiled(responses: list[dict[str, Any]]) -> None:
    """Refuse a fit the profiler cannot sweep one factor at a time in coded units: a mixture's, or one in actual units.

    Raises
    ------
    ValueError
        If a response's model is a Scheffe mixture model, or its coefficients are in actual units.
    """
    from process_improve.experiments.designs_mixture_constrained import SCHEFFE_MODELS  # noqa: PLC0415

    for response in responses:
        if (response.get("model_summary") or {}).get("model") in SCHEFFE_MODELS:
            raise ValueError(
                "A mixture's components add up to 1, so one cannot move while the others stay: use the "
                "'cox_trace' plot, which moves the others in proportion."
            )
        if response.get("coding") == "actual":
            raise ValueError(
                "The coefficients are in actual units, but the profiler evaluates the model at coded settings: "
                "fit it with analyze_experiment(..., coding='coded') and pass that result."
            )


def _response_label(response: dict[str, Any], fallback: str | None) -> str:
    """Return a response's name, as the scale its model is fitted on: ``log(y)`` for a fit of the logarithm."""
    name = str(response.get("name") or fallback or "Response")
    transform = (response.get("model_summary") or {}).get("transform")
    return f"{transform}({name})" if transform and transform != "none" else name


def _desirability_profile(
    responses: list[dict[str, Any]], profiles: list[dict[str, Any]], factors: list[str]
) -> dict[str, Any]:
    """Return the composite desirability along each trace and at the point, as the optimizer works it out."""
    every = [np.concatenate([p["along"][f]["predicted"] for f in factors] + [[p["at_point"]]]) for p in profiles]
    goals = [_resolve_goal_bounds(r, [values.tolist()]) for r, values in zip(responses, every, strict=True)]
    importances = [r.get("importance", 1.0) for r in responses]

    def composite(predicted: list[float]) -> float:
        """Return the composite desirability of one prediction of each response."""
        each = [individual_desirability(v, goal) for v, goal in zip(predicted, goals, strict=True)]
        return overall_desirability(each, goals, importances)

    along = {
        f: {
            "predicted": np.array(
                [composite(list(v)) for v in zip(*(p["along"][f]["predicted"] for p in profiles), strict=True)]
            ),
            "half": None,
        }
        for f in factors
    }
    return {"name": "Desirability", "along": along, "at_point": composite([p["at_point"] for p in profiles])}
