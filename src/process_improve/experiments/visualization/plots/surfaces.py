"""Response-surface plots: contour, 3D surface, prediction variance.

These plots evaluate a fitted model over a 2D grid of two factors
(holding others at their center or ``hold_values``).  They answer
questions like Q47 ("How do I draw a contour plot?") and Q121
("BBD contour plots and optimal salt/temperature/time").

Given a ``region`` with limits on the settings, the contour and
prediction-variance plots shade the settings that cannot be run, and the
3D surface leaves them out.
"""

from __future__ import annotations

import contextlib
import math
import numbers
import re
import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from process_improve._warnings import user_stacklevel
from process_improve.experiments._analyses.transforms import to_model_scale
from process_improve.experiments.visualization.plots.registry import (
    _CODED_LIMIT,
    BasePlot,
    RandomEffectsOption,
    register_plot,
)
from process_improve.visualization.colors import CANNOT_RUN_FILL, DOE_PALETTE
from process_improve.visualization.spec import (
    Annotation,
    ChartSpec,
    Encoding,
    LayerSpec,
    PanelSpec,
)
from process_improve.visualization.types import AnnotationType, MarkType

if TYPE_CHECKING:
    from process_improve.experiments.region import DesignRegion

# ---------------------------------------------------------------------------
# Shared model evaluator
# ---------------------------------------------------------------------------


#: A power of a factor as a model term: ``I(A ** 2)`` or ``np.power(A, 2)``.
_POWER_TERM = re.compile(r"I\(\w+\s*\*\*\s*\d+\)|(?:np\.)?power\(\w+\s*,\s*\d+\)")

#: A contrast column of a factor of labels: ``C[S.x]`` (sum) or ``C[T.x]`` (treatment), or ``C(C)[T.x]`` in a formula.
_CONTRAST = re.compile(r"(?:C\((\w+)\)|(\w+))\[([ST])\.([^\]]+)\]")


def _factor_coding(plot: BasePlot) -> dict[str, dict[str, Any]]:
    """Return how each factor was coded for the fit, or for the fit of each response of an optimizer's result."""
    results = plot.analysis_results
    merged: dict[str, dict[str, Any]] = {}
    for key in ("optimization", "desirability"):
        for response in (results.get(key) or {}).get("responses") or []:
            merged |= response.get("factor_coding") or {}
    return merged | (results.get("factor_coding") or {})


def _span(how: dict[str, Any] | None) -> tuple[float, float] | None:
    """Return the middle and the half-width of a numeric factor's range, or None without one (or for labels)."""
    if how is None or isinstance(how["low"], str):
        return None
    low, high = float(how["low"]), float(how["high"])
    return (low + high) / 2.0, (high - low) / 2.0


def _level_name(level: Any) -> str:  # noqa: ANN401
    """Return a level as text, with a number written one way: ``C(x)[T.20.0]`` names the level 20."""
    try:
        return f"{float(level):.9g}"
    except ValueError:
        return str(level)


def _coded_setting(how: dict[str, Any] | None, factor: str, value: Any) -> float:  # noqa: ANN401
    """Return a factor's setting as a coded number: a number as it is, and either of two labels as -1 or +1.

    Raises
    ------
    ValueError
        If the setting is a label, and not one of the two that the fit coded.
    """
    if not isinstance(value, str):
        return float(value)
    labels = [how["low"], how["high"]] if how and isinstance(how["low"], str) else []
    if value not in labels:
        wanted = f"one of {labels}, or a number from -1 to 1" if labels else "a number, in coded units"
        raise ValueError(f"The factor {factor!r} is held at {value!r}; hold it at {wanted}.")
    return -1.0 if value == labels[0] else 1.0


class _FittedModel:
    """A fitted model at any settings: the one evaluation behind every plot that draws a model.

    A setting is a coded number, or a label for a factor of labels. A factor that a setting does not
    name is at its center: 0 for a number, the average over its levels for a factor of labels, and the
    average block for the block contrasts, whichever contrasts the fit coded them with. The model is
    evaluated by ``optimization._matrix_over``, as the optimizer and ``feasible_region`` evaluate it.

    The settings are coded whatever scale the coefficients are on. Those of a fit in actual units
    (``coding="actual"``) are evaluated at the settings' own values, through the fit's
    ``factor_coding``; a factor that is not in it was on the coded scale when it was fitted.

    Parameters
    ----------
    plot : BasePlot
        The plot, for the coding of its ``analysis_results`` and the labels in its ``design_data``.
    response : dict or None
        One response of several, with its ``coefficients``. None takes ``plot.analysis_results``.

    Raises
    ------
    ValueError
        If the model is of a blend: its components sum to 1, so a plot over the coded box of the
        factors would hold a component at 0 and draw negative proportions.
    """

    def __init__(self, plot: BasePlot, response: dict[str, Any] | None = None) -> None:
        from process_improve.experiments.optimization import _monomials  # noqa: PLC0415

        self.response = plot.analysis_results if response is None else response
        self.coefficients = list(self.response.get("coefficients") or [])
        self.coding = _factor_coding(plot) | (self.response.get("factor_coding") or {})
        terms = [entry["term"] for entry in self.coefficients]
        summary = self.response.get("model_summary") or {}
        _refuse_blend(terms, summary.get("model"))
        self.in_actual_units = self.response.get("coding", plot.analysis_results.get("coding")) == "actual"
        # Each factor of labels with its contrast columns: (column, "S" or "T", level).
        self.contrasts: dict[str, list[tuple[str, str, str]]] = {}
        for part in dict.fromkeys(part.strip() for term in terms for part in term.split(":")):
            if found := _CONTRAST.fullmatch(part):
                factor = found.group(1) or found.group(2)
                self.contrasts.setdefault(factor, []).append((part, found.group(3), _level_name(found.group(4))))
        # The level without a contrast of its own is named by the coding of two labels, else by the runs.
        self.other_level = {factor: self._other_level(factor, _coded_runs(plot)) for factor in self.contrasts}
        parts = dict.fromkeys(part for term in terms for product, _ in _monomials(term) for part in product)
        self.numbers = [part for part in parts if not re.search(r"[()\[\]]", part)]

    @property
    def factors(self) -> list[str]:
        """The factors the model's terms name, and its block contrasts."""
        return [*self.numbers, *self.contrasts]

    def _other_level(self, factor: str, rows: list[dict[str, Any]]) -> str | None:
        """Return the level that has no contrast column of its own, or None when nothing names it."""
        named = {level for _, _, level in self.contrasts[factor]}
        labels = self._two_labels(factor)
        known = labels or [self._level(factor, row[factor]) for row in rows if not pd.isna(row.get(factor))]
        others = set(known) - named
        return others.pop() if len(others) == 1 else None

    def _two_labels(self, factor: str) -> list[str]:
        """Return the two labels the fit coded as -1 and +1, or [] for any other factor."""
        how = self.coding.get(factor)
        return [_level_name(how["low"]), _level_name(how["high"])] if how and isinstance(how["low"], str) else []

    def _own_units(self, factor: str, coded: Any) -> Any:  # noqa: ANN401
        """Return coded settings of a numeric factor in the units of the fit's coefficients."""
        span = _span(self.coding.get(factor)) if self.in_actual_units else None
        return coded if span is None else span[0] + span[1] * coded

    def _level(self, factor: str, value: Any) -> str:  # noqa: ANN401
        """Return the name of the level a setting is at; a number is a coded setting."""
        return _level_name(value if isinstance(value, str) else self._own_units(factor, value))

    def sweepable(self, names: Sequence[str]) -> list[str]:
        """Return the factors with a coded range to draw along: all but those of three or more labels."""
        return [name for name in names if len(self.contrasts.get(name, [])) < 2]

    def _fractions(self, factor: str, value: Any) -> dict[str | None, float]:  # noqa: ANN401
        """Return how much of each level a setting of a factor of labels is; None is the level without a contrast."""
        named = [level for _, _, level in self.contrasts[factor]]
        levels: list[str | None] = [*named, None]
        if value == "" or pd.isna(value):  # not named: the average
            return dict.fromkeys(levels, 1.0 / len(levels))
        labels, other = self._two_labels(factor), self.other_level[factor]
        if labels and not isinstance(value, str):  # on their coded scale
            of_named = (1.0 + float(value) * (1.0 if named[0] == labels[1] else -1.0)) / 2.0
            return {named[0]: of_named, None: 1.0 - of_named}
        at = self._level(factor, value)
        if at in named or at == other:
            return {level: float(level == (at if at in named else None)) for level in levels}
        raise ValueError(
            f"The factor {factor!r} has labels, not a coded range, and {value!r} is not one of those known: "
            f"{[*named, *([other] if other else [])]}"
            + (". " if other else " and one more, which design_data names when it is given. ")
            + "Hold it at one of its labels, and draw the plot over other factors."
        )

    def columns(self, settings: pd.DataFrame) -> pd.DataFrame:
        """Return the columns the model's terms multiply together, a row for each of some settings."""
        columns: dict[str, np.ndarray] = {}
        for name in self.numbers:
            given = settings[name].tolist() if name in settings else [0.0] * len(settings)
            coded = np.array([_coded_setting(self.coding.get(name), name, value) for value in given])
            columns[name] = self._own_units(name, coded)
        for factor, contrasts in self.contrasts.items():
            given = settings[factor].tolist() if factor in settings else [""] * len(settings)
            of_each = {value: self._fractions(factor, value) for value in dict.fromkeys(given)}
            for column, kind, level in contrasts:
                # A sum contrast is -1 at the level without one, a treatment contrast 0.
                columns[column] = np.array([of_each[v][level] - (kind == "S") * of_each[v][None] for v in given])
        return pd.DataFrame(columns, index=range(len(settings)))

    def _lines(self, factors: Sequence[str], held: dict[str, Any]) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Return the model's columns, their values with some factors at the center, and each factor's rise in them.

        A column is a straight line in a factor's coded setting, whatever the units and contrasts of the fit.
        """
        center = {**held, **dict.fromkeys(factors, 0.0)}
        columns = self.columns(pd.DataFrame([center, *({**center, factor: 1.0} for factor in factors)]))
        values = columns.to_numpy(dtype=float)
        return [str(name) for name in columns], values[0], values[1:] - values[0]

    def slopes_at_center(self, factors: Sequence[str]) -> dict[str, float]:
        """Return the model's slope along each of some factors at the center, per coded unit."""
        from process_improve.experiments.optimization import _tangent  # noqa: PLC0415

        names, center, rise = self._lines(factors, {})
        slopes, _ = _tangent(self.coefficients, names, center)
        return dict(zip(factors, (rise @ slopes).tolist(), strict=True))

    def second_order(self, factors: Sequence[str], held: dict[str, Any]) -> tuple[float, np.ndarray, np.ndarray]:
        """Return ``b0``, ``b`` and ``B`` of ``b0 + b'x + x'Bx`` in some factors' coded settings, the others held.

        Raises
        ------
        ValueError
            If the model has a term beyond second order.
        """
        from process_improve.experiments.optimization import _extract_b_and_B, _Frame  # noqa: PLC0415

        names, center, rise = self._lines(factors, held)
        return _Frame(center, rise).surface(*_extract_b_and_B(self.coefficients, names))

    def matrix(self, settings: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return the model matrix at some settings, a column for each term, and the coefficients.

        Raises
        ------
        ValueError
            If a term is not a product of whole powers of the factors, such as ``np.log(A)``, or a
            factor of labels is at a label it does not have.
        """
        from process_improve.experiments.optimization import _matrix_over  # noqa: PLC0415

        columns = self.columns(settings)
        model = {"coefficients": self.coefficients, "factor_names": list(columns)}
        return _matrix_over(model, columns, str(self.response.get("name") or self.response.get("response_name") or "y"))

    def predict(self, settings: pd.DataFrame) -> np.ndarray:
        """Return the model's prediction at each of some settings: 0 for a response without a model."""
        if not self.coefficients:
            return np.zeros(len(settings))
        matrix, coefficients = self.matrix(settings)
        return matrix @ coefficients

    def at(self, point: dict[str, Any]) -> float:
        """Return the model's prediction at one point."""
        return float(self.predict(pd.DataFrame([point]))[0])


def _refuse_blend(terms: list[str], model: str | None) -> None:
    """Refuse a Scheffe model of a blend: one so named, or one with cross-products, no intercept and no power."""
    from process_improve.experiments.designs_mixture_constrained import SCHEFFE_MODELS  # noqa: PLC0415

    crossed = any(":" in term for term in terms)
    powered = any(_POWER_TERM.search(term) for term in terms)
    if model in SCHEFFE_MODELS or (crossed and not powered and "Intercept" not in terms):
        msg = (
            "The model is a Scheffe model of a blend (no intercept and no squared terms): its components sum to 1. "
            "This plot draws a model over the coded box of its factors, from -1 to +1 each, where a component "
            "would be held at 0 and drawn at negative proportions. A blend is drawn on a ternary plot "
            "(plot_type='ternary') or along its Cox directions (plot_type='cox_trace'); optimize_responses finds "
            "its stationary blend (method='stationary_point') and its best blend (method='desirability' with the "
            "mixture region)."
        )
        raise ValueError(msg)


def _runs_in_own_units(plot: BasePlot) -> bool:
    """Report whether ``design_data`` is the runs in the factors' own units, and not in coded units.

    The runs an analysis was given and the coded design are both natural to pass beside its result. They
    are told apart by the ranges known for the factors, from the fit's coding or the ``region``: a design
    runs from about -1 to +1 in coded units, so the reading that puts the ends of the runs nearer to those
    two, over all the factors, is the one meant.
    """
    as_given = read_as_own = 0.0
    for factor in _ranged_factors(plot):
        low, high = _factor_range(plot, factor) or (-1.0, 1.0)
        values = [float(r[factor]) for r in plot.design_data if _is_finite(r.get(factor))]
        if values:
            ends = np.array([min(values), max(values)])
            as_given += float(np.abs(ends - (-1.0, 1.0)).sum())
            read_as_own += float(np.abs((ends - (low + high) / 2) / ((high - low) / 2) - (-1.0, 1.0)).sum())
    return read_as_own < as_given


def _ranged_factors(plot: BasePlot) -> list[str]:
    """Return the factors whose range in their own units the fit's coding or a box ``region`` gives."""
    names = list(_factor_coding(plot))
    with contextlib.suppress(ValueError):  # a blend's region has no coded units, and most plots ignore it
        region = plot._get_region()
        names += region.names if region is not None else []
    return [name for name in dict.fromkeys(names) if _factor_range(plot, name) is not None]


def _is_finite(value: Any) -> bool:  # noqa: ANN401
    """Report whether a run's setting is a finite number."""
    return isinstance(value, numbers.Real) and math.isfinite(value)


def _coded_runs(plot: BasePlot) -> list[dict[str, Any]]:
    """Return ``design_data`` with each numeric factor in coded units, and either of two labels as -1 or +1."""
    coding = _factor_coding(plot)
    labels = {f: {how["low"]: -1.0, how["high"]: 1.0} for f, how in coding.items() if isinstance(how["low"], str)}
    ranges = {f: _factor_range(plot, f) for f in _ranged_factors(plot)} if _runs_in_own_units(plot) else {}

    def coded(factor: str, value: Any) -> Any:  # noqa: ANN401
        """Return one setting in coded units; rounded, so that the ends of a range are -1 and +1 exactly."""
        if (span := ranges.get(factor)) is not None and _is_finite(value):
            return round((float(value) - (span[0] + span[1]) / 2) / ((span[1] - span[0]) / 2), 12)
        return labels.get(factor, {}).get(value, value) if isinstance(value, str) else value

    return [{name: coded(name, value) for name, value in row.items()} for row in plot.design_data]


def _as_given(plot: BasePlot, factor: str, coded: np.ndarray) -> np.ndarray:
    """Return coded settings of a factor in the units its runs in ``design_data`` are in."""
    low, high = (_factor_range(plot, factor) if _runs_in_own_units(plot) else None) or (-1.0, 1.0)
    return (low + high) / 2 + (high - low) / 2 * coded


def _extent(plot: BasePlot, factor: str) -> float:
    """Return how far the grid reaches along ``factor`` from the center, in coded units (#799).

    It is ``plot.extent`` when given (one number, or one per factor), else the largest
    absolute coded value of the factor over ``design_data``, and at least 1: a composite
    design's axial runs at plus or minus alpha, which carry its curvature, stay in view.
    """
    given = plot.extent.get(factor) if isinstance(plot.extent, dict) else plot.extent
    if given is not None:
        if not (np.isfinite(given) and given > 0):
            raise ValueError(f"The extent of {factor!r} must be a positive number of coded units; got {given!r}.")
        return float(given)
    _warn_of_uncoded_runs(runs := _coded_runs(plot), [factor])
    return max([1.0, *(abs(float(r[factor])) for r in runs if _is_finite(r.get(factor)))])


def _warn_of_uncoded_runs(runs: list[dict[str, Any]], factors: Sequence[str]) -> None:
    """Warn of runs far outside the coded range, of factors whose range nothing gives."""
    reach = {f: max((abs(float(r[f])) for r in runs if _is_finite(r.get(f))), default=0.0) for f in factors}
    if beyond := {name: value for name, value in reach.items() if value > _CODED_LIMIT}:
        warnings.warn(
            f"The runs in design_data are drawn in coded units (-1 to +1 over a factor's range), and they reach "
            f"{beyond}, beyond {_CODED_LIMIT:g} coded units. If they are in actual units, code them, or pass what "
            "gives the factors' ranges: analysis_results from analyze_experiment, or a region.",
            UserWarning,
            stacklevel=user_stacklevel(),
        )


def _factor_range(plot: BasePlot, factor: str) -> tuple[float, float] | None:
    """Return the actual values of ``factor`` at coded -1 and +1, from the fit's coding or the region, or None."""
    coding = _factor_coding(plot).get(factor)
    if coding is not None:
        return None if isinstance(coding["low"], str) else (float(coding["low"]), float(coding["high"]))
    region = plot._get_region()
    if region is not None and factor in region.names:
        j = region.names.index(factor)
        return float(region._low[j]), float(region._high[j])
    return None


def _compute_grid(
    model: _FittedModel,
    axes: tuple[str, str],
    hold_values: dict[str, Any],
    n_grid: int = 50,
    extents: tuple[float, float] = (1.0, 1.0),
) -> tuple[list[float], list[float], list[list[float]]]:
    """Evaluate model over a meshgrid for two factors.

    Parameters
    ----------
    model : _FittedModel
        The fitted model.
    axes : tuple[str, str]
        The two factors to sweep, along x and along y.
    hold_values : dict[str, float or str]
        Fixed values for all other factors; one not named is at its center.
    n_grid : int
        Grid resolution per axis.
    extents : tuple[float, float]
        How far the grid reaches from the center along x and along y, in coded units.

    Returns
    -------
    tuple[list[float], list[float], list[list[float]]]
        x_grid, y_grid, z_matrix (row-major).
    """
    x_grid = np.linspace(-extents[0], extents[0], n_grid)
    y_grid = np.linspace(-extents[1], extents[1], n_grid)
    gx, gy = np.meshgrid(x_grid, y_grid)
    settings = pd.DataFrame({**hold_values, axes[0]: gx.ravel(), axes[1]: gy.ravel()})
    return x_grid.tolist(), y_grid.tolist(), model.predict(settings).reshape(gx.shape).tolist()


def _limit_slack(
    region: DesignRegion,
    axes: tuple[str, str],
    grid: tuple[list[float], list[float]],
    hold_values: dict[str, Any],
) -> np.ndarray:
    """Return how far each grid point is from meeting every limit: ``<= 0`` exactly where it can be run.

    ``axes`` names the factors along x and y, and ``grid`` holds their values; rows follow
    the y values and columns the x values, as in a plot's ``z_matrix``. The grid and
    ``hold_values`` are in coded units, which the region's factor ranges define; a factor
    of the region that is neither plotted nor held is at the center of its range.
    A straight limit's slack is its signed distance from its boundary, linear over the
    grid, so a contour of it at zero is drawn straight. Where a curved limit cannot be
    evaluated (``sqrt`` or ``log`` of a negative number) or is infinite, the setting
    cannot be run, and its slack is set one above the largest finite slack (an infinite
    allowed value one below the smallest): a figure's JSON writes ``inf`` and ``NaN`` as
    ``null``, which Plotly leaves unshaded and the ECharts mask drops.

    Raises
    ------
    ValueError
        If the region names neither plotted factor, so it cannot vary over the plot.
    """
    names = region.names
    factor_x, factor_y = axes
    x_grid, y_grid = grid
    if factor_x not in names and factor_y not in names:
        raise ValueError(
            f"The region's factors {names} include neither {factor_x!r} nor {factor_y!r}, the factors plotted; "
            "give the region over the same factors as the plot."
        )
    gx, gy = np.meshgrid(np.asarray(x_grid, dtype=float), np.asarray(y_grid, dtype=float))
    coded = np.zeros((gx.size, len(names)))
    for j, name in enumerate(names):
        if name == factor_x:
            coded[:, j] = gx.ravel()
        elif name == factor_y:
            coded[:, j] = gy.ravel()
        else:
            coded[:, j] = float(hold_values.get(name, 0.0))
    return _finite(region._limit_slack(coded).reshape(gx.shape))


def _finite(slack: np.ndarray) -> np.ndarray:
    """Return the slack with ``NaN`` and ``+inf`` one above its largest finite value and 0, ``-inf`` one below."""
    finite = slack[np.isfinite(slack)]
    above = max(float(finite.max()) if finite.size else 0.0, 0.0) + 1.0
    below = min(float(finite.min()) if finite.size else 0.0, 0.0) - 1.0
    return np.where(np.isnan(slack) | (slack == np.inf), above, np.where(slack == -np.inf, below, slack))


def _cannot_run_metadata(ruled_out: np.ndarray | list) -> dict[str, float]:
    """Return the fraction of the grid that cannot be run, under its name and, until 3.0, its former one."""
    fraction = float(np.mean(ruled_out))
    return {"cannot_run_fraction": fraction, "cannot_run_share": fraction}  # the share key: deprecated since 2.10.0


def _cannot_run_layer(
    slack: np.ndarray, x_grid: list[float], y_grid: list[float], x_title: str, y_title: str
) -> LayerSpec:
    """Return the layer that shades the settings that cannot be run: a constraint contour of the slack at zero.

    The settings where the slack is at most zero are kept clear; the rest are shaded
    with :data:`~process_improve.visualization.colors.CANNOT_RUN_FILL`, translucent so
    the response stays readable beneath.
    """
    return LayerSpec(
        mark=MarkType.contour,
        data=[],
        x=Encoding(field="x", title=x_title),
        y=Encoding(field="y", title=y_title),
        name="Cannot be run",
        style={
            "x_grid": list(x_grid),
            "y_grid": list(y_grid),
            "z_matrix": slack.tolist(),
            "contours": {"type": "constraint", "operation": "<=", "value": 0},
            "fillcolor": CANNOT_RUN_FILL,
            "hoverinfo": "skip",
            "showscale": False,
            "showlabels": False,
        },
    )


def _shading(
    plot: BasePlot,
    axes: tuple[str, str],
    grid: tuple[list[float], list[float]],
    titles: tuple[str, str],
    shown: tuple[list[float], list[float]] | None = None,
) -> tuple[LayerSpec | None, dict[str, Any]]:
    """Return a plot's shading layer and the metadata saying how much it covers, or ``(None, {})`` without limits.

    ``grid`` is in coded units; ``shown`` is the same grid in the plot's axis units, when they differ.
    """
    region = plot._get_region()
    if region is None or not region.constraints:
        return None, {}
    slack = _limit_slack(region, axes, grid, plot.hold_values)
    layer = _cannot_run_layer(slack, *(shown or grid), *titles)
    return layer, _cannot_run_metadata(~(slack <= 0))


# ---------------------------------------------------------------------------
# Contour plot
# ---------------------------------------------------------------------------


#: The layers a contour plot can add from the canonical analysis of its model (#799).
_OVERLAYS = ("stationary_point", "canonical_axes")


def _clip_line(
    point: tuple[float, float], direction: tuple[float, float], extents: tuple[float, float]
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Return where the line through ``point`` along ``direction`` enters and leaves the plotted box.

    The box is ``[-ex, ex] x [-ey, ey]`` for ``extents`` ``(ex, ey)``, in coded units. None
    when the direction has no part in the plotted plane (an axis across the slice) or the
    line misses the box.
    """
    (px, py), (dx, dy) = point, direction
    if math.hypot(dx, dy) < 1e-9:
        return None
    enter, leave = -math.inf, math.inf
    for position, step, reach in ((px, dx, extents[0]), (py, dy, extents[1])):
        if abs(step) < 1e-12:
            if abs(position) > reach:
                return None
            continue
        first, second = (-reach - position) / step, (reach - position) / step
        enter, leave = max(enter, min(first, second)), min(leave, max(first, second))
    if not enter < leave:
        return None
    return (px + enter * dx, py + enter * dy), (px + leave * dx, py + leave * dy)


@register_plot("contour")
class ContourPlot(BasePlot):
    """Contour plot of the response surface for two factors.

    Evaluates the fitted model on a grid of two factors, holding
    remaining factors at their center (or at ``hold_values``).  When
    ``design_data`` is also provided the experimental points are
    overlaid as a scatter layer with hover text giving every factor
    level and the observed response.  Replicated points are jittered
    slightly so they are individually visible.

    Data sources
    ------------
    Requires ``analysis_results`` with ``"coefficients"`` key and
    ``factors_to_plot`` (exactly 2 factors).  Optionally accepts
    ``design_data`` for the experimental-point overlay and
    ``factor_labels`` (a ``{symbol: full_name}`` mapping) for the
    axis titles.

    With a ``region`` that has limits on the settings, a second layer, after
    the response, shades the settings that cannot be run with the other
    factors held at ``hold_values``: a constraint contour of the limits' slack
    at zero (``"Cannot be run"``). The experimental points are drawn last, on
    top. Without a region, or with one without limits, the figure is the same
    as before.

    The grid covers every run in ``design_data`` (see ``extent``), so a
    composite design's axial runs lie inside the plot (#799). ``overlays``
    draws the canonical analysis of the model
    (``optimize_responses(..., method="canonical_analysis")``), which shows,
    for example, where a ridge runs: ``"stationary_point"`` marks the
    stationary point with its classification, and ``"canonical_axes"`` draws
    each canonical axis through it with its eigenvalue. With more than two
    factors the plot is a slice at ``hold_values``, and the point and axes are
    drawn at their plotted coordinates; the slice passes through the
    stationary point only when the other factors are held at its coordinates.

    Parameters
    ----------
    units : {"coded", "actual"}
        The units of the axes. ``"actual"`` draws every layer in the factors'
        own units, from ``analysis_results["factor_coding"]``, which
        :func:`~process_improve.experiments.analysis.analyze_experiment`
        returns, or else from the ranges of the ``region``'s factors.
        ``hold_values`` stay in coded units. Default
        ``"coded"``.
    overlays : sequence of str
        Any of ``"stationary_point"`` and ``"canonical_axes"``; they need a
        second-order model. Default none.
    **kwargs
        The parameters of
        :class:`~process_improve.experiments.visualization.plots.registry.BasePlot`.
    """

    def __init__(self, *, units: str = "coded", overlays: Sequence[str] = (), **kwargs: Any) -> None:  # noqa: ANN401
        super().__init__(**kwargs)
        if units not in ("coded", "actual"):
            raise ValueError(f"units must be 'coded' or 'actual'; got {units!r}.")
        overlays = (overlays,) if isinstance(overlays, str) else tuple(overlays)
        unknown = [name for name in overlays if name not in _OVERLAYS]
        if unknown:
            raise ValueError(f"Unknown overlays {unknown}; choose from {list(_OVERLAYS)}.")
        self.units = units
        self.overlays = overlays

    def to_spec(self) -> ChartSpec:
        """Build a contour ChartSpec.

        Returns
        -------
        ChartSpec
        """
        if not self._get_coefficients():
            return ChartSpec(title="Contour Plot - no coefficients")

        model = _FittedModel(self)
        factors = self.factors_to_plot or model.sweepable(self._get_factor_names())
        if len(factors) < 2:
            return ChartSpec(title="Contour Plot - need at least 2 factors")

        factor_x, factor_y = factors[0], factors[1]
        x_title = self._axis_title(factor_x)
        y_title = self._axis_title(factor_y)
        shown = (self._to_axis(factor_x), self._to_axis(factor_y))

        extents = (_extent(self, factor_x), _extent(self, factor_y))
        x_grid, y_grid, z_matrix = _compute_grid(model, (factor_x, factor_y), self.hold_values, extents=extents)
        grid_shown = (shown[0](x_grid), shown[1](y_grid))

        contour_layer = LayerSpec(
            mark=MarkType.contour,
            data=[],  # Data is in style for grid-based plots
            x=Encoding(field="x", title=x_title),
            y=Encoding(field="y", title=y_title),
            name="Response",
            style={
                "x_grid": grid_shown[0],
                "y_grid": grid_shown[1],
                "z_matrix": z_matrix,
            },
        )

        layers: list[LayerSpec] = [contour_layer]
        axes = (factor_x, factor_y)
        shading, shaded = _shading(self, axes, (x_grid, y_grid), (x_title, y_title), grid_shown)
        if shading is not None:
            layers.append(shading)
        overlay_layers, overlaid = self._overlay_layers(axes, extents, shown)
        layers.extend(overlay_layers)
        point_layer = self._build_design_point_layer(factor_x, factor_y, shown)
        if point_layer is not None:
            layers.append(point_layer)

        panel = PanelSpec(
            layers=layers,
            annotations=_zero_reference_lines(shown[0]([0.0])[0], shown[1]([0.0])[0]),
            title=f"Contour Plot: {x_title} x {y_title}",
            x_title=x_title,
            y_title=y_title,
            backend_hints={"equal_aspect": self.units == "coded"},
        )

        return ChartSpec(
            panels=[panel],
            title=f"Contour Plot: {x_title} x {y_title}",
            plot_type="contour",
            metadata={
                "factors": [factor_x, factor_y],
                "factor_labels": {factor_x: x_title, factor_y: y_title},
                "hold_values": self.hold_values,
                "units": self.units,
                "extent": {factor_x: extents[0], factor_y: extents[1]},
                **shaded,
                **overlaid,
            },
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _axis_title(self, factor: str) -> str:
        """Return the full-name axis label for *factor*, falling back to the symbol."""
        label = self.factor_labels.get(factor)
        if not label or label == factor:
            return factor
        return f"{label} ({factor})"

    def _to_axis(self, factor: str) -> Callable[[Sequence[float]], list[float]]:
        """Return the map from coded values of ``factor`` to the units of its axis."""
        if self.units == "coded":
            return lambda values: [float(v) for v in values]
        low, high = self._actual_range(factor)
        centre, half = (low + high) / 2.0, (high - low) / 2.0
        return lambda values: [centre + half * float(v) for v in values]

    def _actual_range(self, factor: str) -> tuple[float, float]:
        """Return the actual values of ``factor`` at coded -1 and +1, from the fit's coding or the region."""
        found = _factor_range(self, factor)
        if found is not None:
            return found
        raise ValueError(
            f"units='actual' needs the range of {factor!r}: pass analysis_results from analyze_experiment, whose "
            "factor_coding holds it, or a region over the plotted factors."
        )

    def _canonical_analysis(self) -> dict[str, Any]:
        """Return ``optimize_responses(..., method="canonical_analysis")`` for the plotted model."""
        from process_improve.experiments.optimization import optimize_responses  # noqa: PLC0415

        coefficients = self._get_coefficients()
        names = list(self.analysis_results.get("factor_names") or self._get_factor_names())
        if not names:  # a bare coefficient list: its first-order terms name the factors
            names = [
                c["term"] for c in coefficients if re.fullmatch(r"[A-Za-z_]\w*", c["term"]) and c["term"] != "Intercept"
            ]
        model: dict[str, Any] = {
            "response_name": self.analysis_results.get("response_name") or self.response_column or "y",
            "factor_names": names,
            "coefficients": coefficients,
        }
        # With its scale: the canonical analysis is of a fit in coded units, and refuses one in actual units.
        model |= {
            key: self.analysis_results[key] for key in ("factor_coding", "coding") if key in self.analysis_results
        }
        problem = f"The overlays {list(self.overlays)} need the canonical analysis of the model"
        try:
            result = optimize_responses([model], method="canonical_analysis")
        except ValueError as err:
            raise ValueError(f"{problem}: {err}") from err
        failed = result["canonical_analysis"].get("error") or result["stationary_point"].get("error")
        if failed:  # a first-order model has no second-order part to analyze
            raise ValueError(f"{problem}: {failed}")
        return result

    def _overlay_layers(
        self,
        axes: tuple[str, str],
        extents: tuple[float, float],
        shown: tuple[Callable[[Sequence[float]], list[float]], ...],
    ) -> tuple[list[LayerSpec], dict[str, Any]]:
        """Return the stationary point and canonical axes layers that ``overlays`` asks for, and their metadata."""
        if not self.overlays:
            return [], {}
        result = self._canonical_analysis()
        point = result["stationary_point"]
        sx, sy = (float(point["stationary_point_coded"][name]) for name in axes)
        kind = str(point["classification"]).replace("_", " ")
        layers: list[LayerSpec] = []
        metadata: dict[str, Any] = {}
        if "stationary_point" in self.overlays:
            at = (shown[0]([sx])[0], shown[1]([sy])[0])
            hover = f"Stationary point, a {kind}<br>{axes[0]}: {at[0]:.4g}<br>{axes[1]}: {at[1]:.4g}"
            hover += f"<br>predicted: {float(point['predicted_response']):.4g}"
            layers.append(
                LayerSpec(
                    mark=MarkType.scatter,
                    data=[{"x": at[0], "y": at[1], "hover": hover}],
                    x=Encoding(field="x"),
                    y=Encoding(field="y"),
                    name=f"Stationary point ({kind})",
                    color=DOE_PALETTE["negative"],
                    style={"size": 14, "symbol": "x", "hover_field": "hover", "edge_color": "#ffffff", "edge_width": 1},
                )
            )
            metadata["stationary_point"] = {
                "coded": {axes[0]: sx, axes[1]: sy},
                "classification": point["classification"],
                "predicted_response": point["predicted_response"],
            }
        if "canonical_axes" in self.overlays:
            analysis = result["canonical_analysis"]
            drawn = []
            for k, (axis, value) in enumerate(zip(analysis["canonical_axes"], analysis["eigenvalues"], strict=True), 1):
                direction = (float(axis["coefficients"][axes[0]]), float(axis["coefficients"][axes[1]]))
                ends = _clip_line((sx, sy), direction, extents)
                if ends is None:
                    continue
                (x0, y0), (x1, y1) = ends
                layers.append(
                    LayerSpec(
                        mark=MarkType.line,
                        data=[
                            {"x": shown[0]([x0])[0], "y": shown[1]([y0])[0]},
                            {"x": shown[0]([x1])[0], "y": shown[1]([y1])[0]},
                        ],
                        x=Encoding(field="x"),
                        y=Encoding(field="y"),
                        name=f"Canonical axis W{k}, eigenvalue {float(value):.3g}",
                        color=DOE_PALETTE["secondary"],
                        style={"width": 2, "dash": "dash"},
                    )
                )
                drawn.append(
                    {"axis": f"W{k}", "eigenvalue": float(value), "direction": dict(zip(axes, direction, strict=True))}
                )
            metadata["canonical_axes"] = drawn
        return layers, metadata

    def _build_design_point_layer(
        self,
        factor_x: str,
        factor_y: str,
        shown: tuple[Callable[[Sequence[float]], list[float]], ...] | None = None,
    ) -> LayerSpec | None:
        """Return a scatter layer of experimental points, or ``None``.

        Replicated points (same coded location) are jittered so they do
        not overlap exactly.  Hover text exposes every factor level for
        the run plus the measured response.
        """
        if not self.design_data:
            return None

        # Each run as it was given, for its hover text, and in coded units, for its place.
        given = [r for r in self.design_data if factor_x in r and factor_y in r]
        rows = [r for r in _coded_runs(self) if factor_x in r and factor_y in r]
        if not rows:
            return None

        # Stable jitter: deterministic per-replicate offset so plots are
        # reproducible across runs.
        rng = np.random.default_rng(seed=0)
        jitter_amplitude = 0.02

        # Group rows by (rounded) coded location to detect replicates.
        groups: dict[tuple[float, float], list[int]] = {}
        for idx, r in enumerate(rows):
            key = (round(float(r[factor_x]), 6), round(float(r[factor_y]), 6))
            groups.setdefault(key, []).append(idx)

        data: list[dict[str, Any]] = []
        for indices in groups.values():
            n_replicates = len(indices)
            for k, idx in enumerate(indices):
                r = rows[idx]
                if n_replicates > 1:
                    dx = float(rng.uniform(-jitter_amplitude, jitter_amplitude))
                    dy = float(rng.uniform(-jitter_amplitude, jitter_amplitude))
                else:
                    dx = dy = 0.0
                x_coded, y_coded = float(r[factor_x]) + dx, float(r[factor_y]) + dy
                point: dict[str, Any] = {
                    "x": shown[0]([x_coded])[0] if shown else x_coded,
                    "y": shown[1]([y_coded])[0] if shown else y_coded,
                    "hover": _format_point_hover(
                        given[idx],
                        factor_x,
                        factor_y,
                        self.response_column,
                        replicate=(k + 1, n_replicates) if n_replicates > 1 else None,
                    ),
                }
                if self.response_column and self.response_column in r:
                    point["response"] = r[self.response_column]
                data.append(point)

        return LayerSpec(
            mark=MarkType.scatter,
            data=data,
            x=Encoding(field="x"),
            y=Encoding(field="y"),
            name="Runs",
            # A white face and a dark edge, which read on every color of the surface's ramp (#1242).
            color="#ffffff",
            opacity=1.0,
            style={
                "size": 8,
                "symbol": "circle",
                "hover_field": "hover",
                "edge_color": "#1a1a1a",
                "edge_width": 1.5,
            },
        )


def _zero_reference_lines(x_centre: float = 0.0, y_centre: float = 0.0) -> list[Annotation]:
    """Solid black axes through the center of the design, coded 0 (issue #5)."""
    style = {"color": "#111111", "dash": "solid", "width": 1}
    return [
        Annotation(
            annotation_type=AnnotationType.reference_line,
            axis="x",
            value=x_centre,
            style=dict(style),
        ),
        Annotation(
            annotation_type=AnnotationType.reference_line,
            axis="y",
            value=y_centre,
            style=dict(style),
        ),
    ]


def _format_point_hover(
    row: dict[str, Any],
    factor_x: str,
    factor_y: str,
    response_column: str | None,
    replicate: tuple[int, int] | None = None,
) -> str:
    """Build the hover string for an experimental point.

    Lists every factor level (not just the two being plotted) so that
    overlapping runs in a fractional or replicated design can still be
    distinguished - see issue #23.
    """
    lines: list[str] = []
    for key, value in row.items():
        if key == response_column:
            continue
        marker = " *" if key in (factor_x, factor_y) else ""
        try:
            val_str = f"{float(value):g}"
        except (TypeError, ValueError):
            val_str = str(value)
        lines.append(f"{key}{marker}: {val_str}")
    if response_column and response_column in row:
        try:
            resp_str = f"{float(row[response_column]):g}"
        except (TypeError, ValueError):
            resp_str = str(row[response_column])
        lines.append(f"{response_column}: {resp_str}")
    if replicate is not None:
        lines.append(f"replicate {replicate[0]} of {replicate[1]}")
    return "<br>".join(lines)


# ---------------------------------------------------------------------------
# 3D Surface plot
# ---------------------------------------------------------------------------


@register_plot("surface_3d")
class Surface3DPlot(BasePlot):
    """3D response surface for two factors.

    Same computation as :class:`ContourPlot` but rendered as an
    interactive 3D surface. With a ``region`` that has limits on the settings,
    the surface is ``None`` (null in JSON, not drawn) over the settings that cannot be run.

    With ``design_data``, the runs on the slice drawn are points at their measured
    response (``response_column``), on the scale the model was fitted on, so a run's
    height above or below the surface is its residual. A run is on the slice when
    every other factor of the model is at the value the plot holds it at; a run
    elsewhere belongs to another surface and is left out. A run without a measured
    response is drawn on the surface.

    Data sources
    ------------
    Requires ``analysis_results`` with ``"coefficients"`` key and
    ``factors_to_plot`` (exactly 2 factors).
    """

    def to_spec(self) -> ChartSpec:
        """Build a 3D surface ChartSpec.

        Returns
        -------
        ChartSpec
        """
        if not self._get_coefficients():
            return ChartSpec(title="3D Surface - no coefficients")

        model = _FittedModel(self)
        factors = self.factors_to_plot or model.sweepable(self._get_factor_names())
        if len(factors) < 2:
            return ChartSpec(title="3D Surface - need at least 2 factors")

        factor_x, factor_y = factors[0], factors[1]
        x_grid, y_grid, z_matrix = _compute_grid(
            model,
            (factor_x, factor_y),
            self.hold_values,
            extents=(_extent(self, factor_x), _extent(self, factor_y)),
        )
        shaded: dict[str, Any] = {}
        heights: list[list[float | None]] = [list(row) for row in z_matrix]
        region = self._get_region()
        if region is not None and region.constraints:
            slack = _limit_slack(region, (factor_x, factor_y), (x_grid, y_grid), self.hold_values)
            ruled_out = ~(slack <= 0)
            # None, not NaN: JSON has no NaN, and both Plotly and ECharts leave a null out of a surface (#1749).
            heights = [
                [None if out else value for out, value in zip(o, row, strict=True)]
                for o, row in zip(ruled_out, z_matrix, strict=True)
            ]
            shaded = _cannot_run_metadata(ruled_out)

        surface_layer = LayerSpec(
            mark=MarkType.surface,
            data=[],
            x=Encoding(field="x", title=factor_x),
            y=Encoding(field="y", title=factor_y),
            z=Encoding(field="z", title="Response"),
            name="Response Surface",
            style={
                "x_grid": x_grid,
                "y_grid": y_grid,
                "z_matrix": heights,
            },
        )

        runs = self._runs_layer(model, (factor_x, factor_y))
        panel = PanelSpec(
            layers=[surface_layer, *([runs] if runs else [])],
            title=f"Response Surface: {factor_x} x {factor_y}",
            x_title=factor_x,
            y_title=factor_y,
            z_title="Response",
        )

        return ChartSpec(
            panels=[panel],
            title=f"Response Surface: {factor_x} x {factor_y}",
            plot_type="surface_3d",
            metadata={
                "factors": [factor_x, factor_y],
                "hold_values": self.hold_values,
                "requires_gl": True,
                **({"n_runs": len(runs.data)} if runs else {}),
                **shaded,
            },
        )

    def _runs_layer(self, model: _FittedModel, pair: tuple[str, str]) -> LayerSpec | None:
        """Return the runs on the slice drawn as points at their measured response, or None when there is none."""
        others = set(model.factors) - set(pair)
        summary = self.analysis_results.get("model_summary") or {}

        def height(row: dict[str, Any]) -> float:
            """Return a run's measured response on the scale the model was fitted on, else its place on the surface."""
            measured = row.get(self.response_column) if self.response_column else None
            if isinstance(measured, int | float) and math.isfinite(measured):
                return float(to_model_scale(np.array([measured]), summary)[0])
            return model.at(row)

        def on_slice(row: dict[str, Any]) -> bool:
            """Report whether a run has both plotted factors, and every other factor of the model where it is held."""
            if not all(name in row for name in (*pair, *others)):
                return False
            drawn = {**self.hold_values, **{name: row[name] for name in pair}}
            return np.allclose(model.columns(pd.DataFrame([row])), model.columns(pd.DataFrame([drawn])), atol=1e-9)

        data = [
            {
                "x": float(row[pair[0]]),
                "y": float(row[pair[1]]),
                "z": height(row),
                "hover": _format_point_hover(given, *pair, self.response_column),
            }
            for given, row in zip(self.design_data, _coded_runs(self), strict=True)
            if on_slice(row)
        ]
        if not data:
            return None
        return LayerSpec(
            mark=MarkType.wireframe,
            data=data,
            x=Encoding(field="x"),
            y=Encoding(field="y"),
            z=Encoding(field="z"),
            name="Runs",
            color="#ffffff",  # a white face and a dark edge, as on the contour plot
            style={"size": 5, "width": 0, "hover_field": "hover", "edge_color": "#1a1a1a", "edge_width": 1.5},
        )


# ---------------------------------------------------------------------------
# Prediction Variance plot
# ---------------------------------------------------------------------------


@register_plot("prediction_variance")
class PredictionVariancePlot(RandomEffectsOption, BasePlot):
    """Prediction variance (scaled) contour for two factors.

    Shows the scaled prediction variance ``n * Var(ŷ) / σ²`` across the
    design space, which depends only on the design geometry, not the
    response values.  The model (see
    :func:`~process_improve.experiments.visualization.plots.design_quality.design_model`)
    is built from every factor of the design; the factors not plotted are held at
    ``hold_values`` (default: 0 for a quantitative factor, the first level for a
    categorical one). With a ``region`` that has limits on the settings, a second
    layer shades the settings that cannot be run, as in :class:`ContourPlot`.

    With ``random_effects`` (see :class:`RandomEffectsOption`) the variance is that of
    ``(X' V^-1 X)^-1``, in units of the run-to-run variance, as ``evaluate_design`` takes it
    for a split-plot design.

    Data sources
    ------------
    Requires ``design_data`` (the design matrix rows); ``factors_to_plot``
    picks the two axes (default: the first two factors).
    """

    def to_spec(self) -> ChartSpec:
        """Build a prediction-variance ChartSpec.

        Returns
        -------
        ChartSpec

        Raises
        ------
        ValueError
            If the design cannot estimate the model, or a plotted factor is not a
            quantitative factor of the design, or ``random_effects`` names the response, a
            column the design lacks, a ratio that is not a finite number of at least 0, or
            runs with no group label.
        """
        from patsy import build_design_matrices  # noqa: PLC0415

        from process_improve.experiments.evaluate import _prediction_variance_at_points  # noqa: PLC0415
        from process_improve.experiments.visualization.plots.design_quality import (  # noqa: PLC0415
            design_context,
            design_frame,
            design_groups,
            design_model,
        )

        if not self.design_data:
            return ChartSpec(title="Prediction Variance - no design data")

        df, factors = design_frame(self)
        axes = self.factors_to_plot or factors
        if len(axes) < 2:
            return ChartSpec(title="Prediction Variance - need at least 2 factors")
        factor_x, factor_y = axes[0], axes[1]
        for f in (factor_x, factor_y):
            if f not in factors or not pd.api.types.is_numeric_dtype(df[f]):
                raise ValueError(f"factors_to_plot names {f!r}, which is not a quantitative factor of the design.")

        model = design_model(self, df, factors)
        ctx = design_context(df, factors, model, design_groups(self))
        assert ctx.XtX_inv is not None  # design_context raises when singular

        # Evaluate scaled prediction variance on a grid; rows follow y, columns follow x.
        n_grid = 40
        x_axis = np.linspace(-_extent(self, factor_x), _extent(self, factor_x), n_grid)
        y_axis = np.linspace(-_extent(self, factor_y), _extent(self, factor_y), n_grid)
        gx, gy = np.meshgrid(x_axis, y_axis)
        points: dict[str, Any] = {}
        for f, column in zip(factors, ctx.factor_names, strict=True):  # the model's name for f: see design_context
            if f == factor_x:
                points[column] = _as_given(self, f, gx.ravel())
            elif f == factor_y:
                points[column] = _as_given(self, f, gy.ravel())
            elif pd.api.types.is_numeric_dtype(df[f]):
                points[column] = _as_given(self, f, np.full(gx.size, float(self.hold_values.get(f, 0.0))))
            else:
                points[column] = np.full(gx.size, self.hold_values.get(f, df[f].iloc[0]), dtype=object)
        (expanded,) = build_design_matrices([ctx.design_info], pd.DataFrame(points), return_type="matrix")
        spv = ctx.N * _prediction_variance_at_points(np.asarray(expanded, dtype=float), ctx.XtX_inv)
        z_matrix = spv.reshape(n_grid, n_grid).tolist()
        x_grid = x_axis.tolist()
        y_grid = y_axis.tolist()

        contour_layer = LayerSpec(
            mark=MarkType.contour,
            data=[],
            x=Encoding(field="x", title=factor_x),
            y=Encoding(field="y", title=factor_y),
            name="SPV",
            style={
                "x_grid": x_grid,
                "y_grid": y_grid,
                "z_matrix": z_matrix,
            },
        )

        layers: list[LayerSpec] = [contour_layer]
        shading, shaded = _shading(self, (factor_x, factor_y), (x_grid, y_grid), (factor_x, factor_y))
        if shading is not None:
            layers.append(shading)

        panel = PanelSpec(
            layers=layers,
            title=f"Prediction Variance: {factor_x} x {factor_y}",
            x_title=factor_x,
            y_title=factor_y,
        )

        return ChartSpec(
            panels=[panel],
            title=f"Scaled Prediction Variance: {factor_x} x {factor_y}",
            plot_type="prediction_variance",
            metadata={"model": model, "hold_values": self.hold_values, "random_effects": self.random_effects, **shaded},
        )
