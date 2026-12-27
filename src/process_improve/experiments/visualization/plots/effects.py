"""Factor-effect plots: main effects, interaction, perturbation, and the prediction profiler.

These plots show how each factor (and factor pairs) affect the response.
They operate on raw design data or analysis results.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from process_improve.experiments._analyses.transforms import transform_label
from process_improve.experiments._desirability import individual_desirability, overall_desirability
from process_improve.experiments.designs_utils import RESERVED_COLUMN_NAMES
from process_improve.experiments.visualization.plots._fitted_model import FittedModel, _is_label, labels_of, settled
from process_improve.experiments.visualization.plots.optimization_plots import (
    _asked,
    _on_its_scale,
    _resolve_goal_bounds,
)
from process_improve.experiments.visualization.plots.registry import BasePlot, _merged, register_plot
from process_improve.experiments.visualization.plots.surfaces import (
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

    The averages are of the runs as they are, not adjusted by a model. Where a factor's levels do
    not hold the other factors evenly, as after a lost run or in an optimal design, part of its
    slope is theirs, and a factor without any effect has a slope. The panel's axis then names
    those factors, the chart's title says what it means, and ``metadata["not_balanced_with"]``
    lists them for each factor. The coefficients of a fitted model separate the two. With
    ``factors_to_plot`` and no fit in ``analysis_results``, only the factors named are compared: a
    slope can still be that of a factor left out.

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
        # The factors a level's average may hold: those drawn, and those of a fit, which names every factor. Without
        # a fit the other columns may be responses, so only the factors named are judged.
        fitted = found if "model_summary" in self.analysis_results else []
        known = [f for f in dict.fromkeys([*(self.factors_to_plot or found), *fitted]) if f in df.columns]
        uneven = {factor: held for factor in factors if (held := _uneven_over(observed, factor, known))}
        for factor, panel in zip(factors, panels, strict=True):
            if len(panels) > 1:  # each panel's title names its factor: an axis title under it would say it again
                panel.x_title = ""
            if factor in uneven:
                panel.x_title = f"{panel.x_title} (not balanced with {self._listed(uneven[factor])})".strip()
        notes = [note for note, holds in ((_MIDDLE_NOTE, marked), (_UNEVEN_NOTE, uneven)) if holds]
        return ChartSpec(
            panels=panels,
            title=f"Main Effects Plot ({'; '.join(notes)})" if notes else "Main Effects Plot",
            plot_type="main_effects",
            layout="grid" if len(panels) > 1 else "single",
            columns=min(len(panels), 4) or 1,
            metadata={"not_balanced_with": uneven},
        )

    def _listed(self, factors: list[str]) -> str:
        """Write the first three of some factors' labels, and how many more there are."""
        more = f" and {len(factors) - 3} more" if len(factors) > 3 else ""
        return ", ".join(map(self._label, factors[:3])) + more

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


#: What an axis marked as not balanced says of its factor's averages.
_UNEVEN_NOTE = "not balanced: an average also holds those factors' effects, so a slope need not be the factor's own"


def _uneven_over(df: pd.DataFrame, factor: str, factors: list[str]) -> list[str]:
    """Return the other factors that a factor's levels do not hold evenly: their main effects are in its averages.

    A factor of numbers is even when its mean is the same at each level, and one of labels when each label is as
    frequent at each.
    """
    uneven = []
    for other in factors:
        columns = df[[other]]
        if other == factor or columns[other].nunique() < 2:
            continue
        if pd.api.types.is_numeric_dtype(columns[other]):
            columns = (columns - columns.min()) / (columns.max() - columns.min())
        else:
            columns = pd.get_dummies(columns.astype(str), dtype=float)
        by_level = columns.groupby(df[factor].to_numpy()).mean()
        if not np.allclose(by_level, by_level.iloc[0], atol=1e-9):
            uneven.append(other)
    return uneven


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

        df = df[df[response].notna()]  # a run without a result has no average to give, nor a line of its own
        label_a, label_b = self._label(factor_a), self._label(factor_b)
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
                x=Encoding(field="level_b", title=label_b, scale=ScaleType.category),
                y=Encoding(field="mean_response", title=f"Mean {response}"),
                name=f"{label_a} = {lv_a}",
                color=color,
                style={"show_points": True, "width": 2},
            )
            layers.append(layer)

        panel = PanelSpec(
            layers=layers,
            title=f"Interaction: {label_a} x {label_b}",
            x_title=label_b,
            y_title=f"Mean {response}",
        )

        return ChartSpec(
            panels=[panel],
            title=f"Interaction Plot: {label_a} x {label_b}",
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
        if not self._get_coefficients():
            return ChartSpec(title="Perturbation Plot - no coefficients")

        model = FittedModel(self)
        factors = self.factors_to_plot or model.sweepable(self._get_factor_names())
        if not factors:
            return ChartSpec(title="Perturbation Plot - no factors")

        # The model is evaluated at each point's full setting, as the contour and surface plots do it:
        # a held factor then keeps its own square and its interactions with the other held factors.
        sweep = np.linspace(-1, 1, 50)
        layers: list[LayerSpec] = []

        y_title = f"Predicted {self._transformed_name() or 'Response'}"
        for i, factor in enumerate(factors):
            predicted = model.predict(self.hold_values, {factor: sweep}, len(sweep))
            data = [{"coded_level": float(x), "predicted": float(y)} for x, y in zip(sweep, predicted, strict=True)]
            color = FACTOR_COLORS[i % len(FACTOR_COLORS)]
            layer = LayerSpec(
                mark=MarkType.line,
                data=data,
                x=Encoding(field="coded_level", title="Coded Factor Level"),
                y=Encoding(field="predicted", title=y_title),
                name=self._label(factor),
                color=color,
                style={"width": 2},
            )
            layers.append(layer)

        panel = PanelSpec(
            layers=layers,
            title="Perturbation Plot",
            x_title="Coded Factor Level" + ("" if self.hold_values else " (Deviation from Center)"),
            y_title=y_title,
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
    range, else in coded units. A factor of labels is a point at each level, which the analysis names
    (``factor_levels``). A blocked fit is profiled at the average block, unless ``hold_values`` names a
    ``Block``. A fit in actual units, or of a mixture, is refused.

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
            If the fit is in actual units or of a mixture, or a ``hold_values`` entry of a factor of labels
            is not one of its levels.
        """
        responses, best = _asked(self)
        if not responses:
            return ChartSpec(title="Prediction Profiler - no coefficients")
        _refuse_unprofiled(responses)
        names = list(self.analysis_results.get("factor_names") or self._get_factor_names())
        factors = self.factors_to_plot or names
        if not factors:
            return ChartSpec(title="Prediction Profiler - no factors")
        every = list(dict.fromkeys([*names, *factors]))  # the model needs a setting of each factor, plotted or not
        coding = _merged(self, "factor_coding")
        known = {f: found for f, found in labels_of(self).items() if f in every}
        labels = {f: found.known for f, found in known.items()}
        # An optimizer sets a factor of two labels at -1 or +1: its low or its high label.
        point = {f: labels[f][0] if f in labels else 0.0 for f in every} | best | self.hold_values
        for f, found in known.items():
            at = point[f] if f in best and f not in self.hold_values else settled(known, f, point[f])
            # An optimizer gives a bound to rounding: -0.9999999999999974 on one platform, -1.0 on another.
            if found.ends is not None and not _is_label(at) and math.isclose(abs(at), 1.0, abs_tol=1e-9):
                at = math.copysign(1.0, at)
            if found.ends is not None and at not in (-1.0, 1.0):
                raise ValueError(f"The factor {f!r} is held at {point[f]!r}; hold it at one of {labels[f]}.")
            point[f] = at if found.ends is None else labels[f][int(at > 0)]
        for f in set(every) - set(known):
            settled(known, f, point[f])  # refuses a label of a factor that has none
        traces = {f: self._trace(f, point, labels.get(f, []), coding) for f in factors}
        names = [_response_label(r, self.analysis_results.get("response_name")) for r in responses]
        profiles = [self._profile(r, n, traces, point) for r, n in zip(responses, names, strict=True)]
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
    ) -> dict[str, Any]:
        """Return a response's prediction and confidence limits along each trace, and at the point."""
        from process_improve.experiments.optimization import _new_run_scatter  # noqa: PLC0415

        model = FittedModel(self, response)

        def predict(settings: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
            """Return the prediction at each of some settings, and the half-width of its interval (or None)."""
            matrix = model.matrix(model.settings(settings, n_rows=len(settings)), len(settings))
            scatter = _new_run_scatter(response, matrix, new_run=False)
            if scatter is None:
                return matrix @ model.values, None
            error, df = scatter
            return matrix @ model.values, error * float(stats.t.ppf(0.5 + self.confidence_level / 2, df))

        along: dict[str, dict[str, Any]] = {}
        for factor, trace in traces.items():
            settings = pd.DataFrame([point] * len(trace["settings"])).assign(**{factor: trace["settings"]})
            predicted, half = predict(settings)
            along[factor] = {"predicted": predicted, "half": half}
        at_point, half = predict(pd.DataFrame([point]))
        interval = None if half is None else (float(at_point[0] - half[0]), float(at_point[0] + half[0]))
        # The metadata keys a response by its name; its axis also says the scale that an optimizer's result names.
        title = name if response.get("model_summary") else _on_its_scale(self, response, name)
        return {"name": name, "title": title, "along": along, "at_point": float(at_point[0]), "interval": interval}

    def _panel(self, factor: str, trace: dict[str, Any], profile: dict[str, Any], row: int, column: int) -> PanelSpec:
        """Return one factor's panel of one response (or of the desirability): its trace, band and point."""
        label = self.factor_labels.get(factor, factor)
        x = Encoding(field="x", title=label, scale=ScaleType.category if trace["label"] else ScaleType.linear)
        y = Encoding(field="y", title=profile["title"])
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
            y_title=f"{profile['title']} = {profile['at_point']:.4g}" if column == 0 else "",
            backend_hints={"share_y": f"row {row}"},
        )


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
    return transform_label(response.get("model_summary") or {}, name)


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
    return {"title": "Desirability", "along": along, "at_point": composite([p["at_point"] for p in profiles])}
