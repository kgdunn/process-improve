"""Plot registry and base class for DOE plot types.

Every concrete plot class decorates itself with ``@register_plot`` to
join the global registry.  The :func:`create_plot` factory is then used
by :func:`~process_improve.experiments.visualization.api.visualize_doe`
to dispatch by ``plot_type`` string.
"""

from __future__ import annotations

import contextlib
import inspect
import math
import numbers
import warnings
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from process_improve._warnings import user_stacklevel
from process_improve.experiments._analyses.transforms import transform_label
from process_improve.univariate.metrics import _check_probability
from process_improve.visualization.adapters.echarts_adapter import EChartsAdapter
from process_improve.visualization.adapters.plotly_adapter import PlotlyAdapter
from process_improve.visualization.spec import ChartSpec

if TYPE_CHECKING:
    from process_improve.experiments.region import DesignRegion

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_PLOT_REGISTRY: dict[str, type[BasePlot]] = {}


def register_plot(plot_type: str):  # noqa: ANN201
    """Class decorator that registers a plot class under *plot_type*.

    Parameters
    ----------
    plot_type : str
        The DOE plot type name (e.g. ``"pareto"``).

    Returns
    -------
    Callable
        The original class, unchanged.
    """

    def decorator(cls: type[BasePlot]) -> type[BasePlot]:
        """Register ``cls`` under ``plot_type`` and return it unchanged."""
        _PLOT_REGISTRY[plot_type] = cls
        return cls

    return decorator


def create_plot(plot_type: str, **kwargs: Any) -> BasePlot:  # noqa: ANN401
    """Instantiate a plot class by its registered name.

    Parameters
    ----------
    plot_type : str
        DOE plot type name.
    **kwargs
        Forwarded to the plot class constructor.

    Returns
    -------
    BasePlot
        An instance of the registered plot class.

    Raises
    ------
    ValueError
        If *plot_type* is not registered.
    TypeError
        If an option is not one the plot's class takes.
    """
    _ensure_discovery()
    if plot_type not in _PLOT_REGISTRY:
        available = sorted(_PLOT_REGISTRY)
        raise ValueError(f"Unknown plot_type {plot_type!r}. Available: {available}")
    cls = _PLOT_REGISTRY[plot_type]
    # The keyword options of the class and of each class it extends: one that passes ``**kwargs`` on names its own.
    taken = {
        name
        for base in cls.__mro__
        if "__init__" in vars(base)
        for name, parameter in inspect.signature(vars(base)["__init__"]).parameters.items()
        if parameter.kind is parameter.KEYWORD_ONLY
    }
    unknown = sorted(set(kwargs) - taken)
    if unknown:
        raise TypeError(f"plot_type {plot_type!r} takes no option {', '.join(map(repr, unknown))}.")
    return cls(**kwargs)


def get_available_plot_types() -> list[str]:
    """Return all registered plot type names.

    Returns
    -------
    list[str]
        Sorted list of plot type names.
    """
    _ensure_discovery()
    return sorted(_PLOT_REGISTRY)


# ---------------------------------------------------------------------------
# Lazy discovery
# ---------------------------------------------------------------------------

_discovery_done = False


def _ensure_discovery() -> None:
    """Import all plot modules to populate the registry.

    Called lazily the first time :func:`create_plot` is invoked.
    """
    global _discovery_done  # noqa: PLW0603
    if _discovery_done:
        return

    import contextlib  # noqa: PLC0415
    import importlib  # noqa: PLC0415

    for module in [
        "process_improve.experiments.visualization.plots.effects",
        "process_improve.experiments.visualization.plots.significance",
        "process_improve.experiments.visualization.plots.diagnostics",
        "process_improve.experiments.visualization.plots.surfaces",
        "process_improve.experiments.visualization.plots.cube_plot",
        "process_improve.experiments.visualization.plots.square_plot",
        "process_improve.experiments.visualization.plots.optimization_plots",
        "process_improve.experiments.visualization.plots.design_quality",
        "process_improve.experiments.visualization.plots.mixture_plots",
    ]:
        with contextlib.suppress(ImportError):
            importlib.import_module(module)

    _discovery_done = True


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


#: A hold value, or a run, beyond this many coded units is taken as a sign of actual (uncoded) units; a rotatable or
#: orthogonal central composite design's axial runs stay inside it for any usual size.
_CODED_LIMIT = 3.0


def _warn_of_uncoded_hold_values(hold_values: dict[str, Any]) -> None:
    """Warn of numeric hold values far outside the coded range: they read as values in actual units.

    Raises
    ------
    ValueError
        If a hold value is a number that is not finite.
    """
    infinite = {
        name: value for name, value in hold_values.items() if isinstance(value, float) and not math.isfinite(value)
    }
    if infinite:
        raise ValueError(f"hold_values must be finite numbers; got {infinite}.")
    beyond = {
        name: value
        for name, value in hold_values.items()
        if isinstance(value, int | float) and abs(value) > _CODED_LIMIT
    }
    if beyond:
        warnings.warn(
            f"hold_values are in coded units (-1 to +1 over a factor's range), and {beyond} lie beyond "
            f"{_CODED_LIMIT:g} coded units: the plot extrapolates the model that far. If they are in actual "
            "units, give (value - center) / half the range instead.",
            UserWarning,
            stacklevel=user_stacklevel(),
        )


def _merged(plot: BasePlot, key: str) -> dict[str, Any]:
    """Return a dict the analysis gives by factor, or that the fits of an optimizer's responses give."""
    results = plot.analysis_results
    merged: dict[str, Any] = {}
    for source in ("optimization", "desirability"):
        for response in (results.get(source) or {}).get("responses") or []:
            merged |= response.get(key) or {}
    return merged | (results.get(key) or {})


# What a plot knows of its factors' ranges and of the units its runs are in. They live here, beside
# ``BasePlot``, so that every module of plots can use them without importing another module of plots.


def _is_label(value: Any) -> bool:  # noqa: ANN401
    """Report whether a setting is a label by its type: anything but a number."""
    return isinstance(value, bool | np.bool_) or not isinstance(value, numbers.Real)


def _is_finite(value: Any) -> bool:  # noqa: ANN401
    """Report whether a run's setting is a finite number."""
    return isinstance(value, numbers.Real) and math.isfinite(value)


def _factor_range(plot: BasePlot, factor: str) -> tuple[float, float] | None:
    """Return the actual values of ``factor`` at coded -1 and +1, from the fit's coding or the region, or None."""
    coding = _merged(plot, "factor_coding").get(factor)
    if coding is not None:
        known = factor in _merged(plot, "factor_levels") or _is_label(coding["low"])
        return None if known else (float(coding["low"]), float(coding["high"]))
    region = plot._get_region()
    if region is not None and factor in region.names:
        j = region.names.index(factor)
        return float(region._low[j]), float(region._high[j])
    return None


def _ranged_factors(plot: BasePlot) -> list[str]:
    """Return the factors whose range in their own units the fit's coding or a box ``region`` gives."""
    names = list(_merged(plot, "factor_coding"))
    with contextlib.suppress(ValueError):  # a blend's region has no coded units, and most plots ignore it
        region = plot._get_region()
        names += region.names if region is not None else []
    return [name for name in dict.fromkeys(names) if _factor_range(plot, name) is not None]


def _runs_in_own_units(plot: BasePlot) -> bool:
    """Report whether ``design_data`` is the runs in the factors' own units, and not in coded units.

    The runs an analysis was given and the coded design are both natural to pass beside its result. They
    are told apart by the ranges known for the factors, from the fit's coding or the ``region``: a design
    runs from about -1 to +1 in coded units, so the reading that puts the ends of the runs nearer to those
    two, over all the factors, is the one meant. Runs that cover little of their range can be either, and
    the numbers do not say: center runs alone of a range from 0 to 1, or runs over the middle half of a range
    from -2 to 2, are misread, and so are coded runs from 0 to 1 of a factor whose range is 0 to 1.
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


def _four_figures(value: float) -> str:
    """Write a number to four significant figures, in full: ``12350`` and ``0.00001235``, never ``1.235e+04``."""
    return np.format_float_positional(float(f"{value:.4g}"), trim="-")


class BasePlot(ABC):
    """Abstract base for all DOE plot classes.

    Subclasses must implement :meth:`to_spec`.  The :meth:`to_plotly`
    and :meth:`to_echarts` methods use the adapters to convert the spec.

    Parameters
    ----------
    analysis_results : dict or None
        Output from :func:`analyze_experiment`.
    design_data : list[dict] or None
        Raw design matrix rows. A plot over the coded box of the factors takes them in coded
        units or in the factors' own: it codes the second by the ranges in ``analysis_results``
        or the ``region``, and without those it warns of runs beyond
        :data:`_CODED_LIMIT` coded units.
    response_column : str or None
        Name of the response column.
    factors_to_plot : list[str] or None
        Factor subset to display.
    hold_values : dict or None
        Fixed values for non-plotted factors, in coded units (-1 to +1 over a factor's
        range), or a label for a factor of labels. A factor not named is at its center: 0, or
        the average over the levels of a factor of labels, or over the blocks. A value beyond
        :data:`_CODED_LIMIT` coded units warns: it reads as a value in actual units,
        which the plot would extrapolate to.
    highlight_significant : bool
        Whether to highlight significant effects.
    confidence_level : float
        Confidence level for reference lines, strictly between 0 and 1.
    factor_labels : dict or None
        Mapping ``{factor_symbol: full_name}`` used for axis labels and
        legend entries.  If a factor symbol is not present in this map
        the symbol itself is used.
    model : str or None
        Model for the design-quality plots (FDS, power curve, prediction
        variance): ``"main_effects"``, ``"interactions"``, ``"quadratic"`` or a
        formula, as in :func:`~process_improve.experiments.evaluate_design`.
        When *None*, the formula of ``analysis_results`` is used, else the
        richest of ``"quadratic"``, ``"interactions"`` and ``"main_effects"``
        that the design can estimate.
    region : DesignRegion, dict or None
        The settings that can be run (a
        :class:`~process_improve.experiments.region.DesignRegion` or its ``to_dict()``
        form), whose factor ranges define the coded units the plots are drawn in.
        The contour and prediction-variance plots shade the settings it rules out,
        and the 3D surface leaves them out. The ternary plot takes the region of a
        blend instead, and marks the blends it rules out. The other plots ignore it.
    extent : float, dict or None
        How far the grid of the contour, 3D surface, prediction-variance, desirability
        and overlay plots reaches from the center, in coded units: one number for both
        axes, or one per factor. By default each axis covers every run in
        ``design_data``, the axial runs of a composite design included, and at least -1
        to 1. The other plots ignore it.
    studentized : bool
        Whether the two residual plots (against the fitted values and against run order) draw
        each run's externally studentized residual, with the limits to judge it by, in place of
        its residual. The other plots ignore it.
    """

    def __init__(  # noqa: PLR0913
        self,
        *,
        analysis_results: dict[str, Any] | None = None,
        design_data: list[dict[str, Any]] | None = None,
        response_column: str | None = None,
        factors_to_plot: list[str] | None = None,
        hold_values: dict[str, bool | float | str] | None = None,
        highlight_significant: bool = True,
        confidence_level: float = 0.95,
        factor_labels: dict[str, str] | None = None,
        model: str | None = None,
        region: DesignRegion | dict[str, Any] | None = None,
        extent: float | dict[str, float] | None = None,
        studentized: bool = False,
    ) -> None:
        _check_probability("confidence_level", confidence_level)
        self.analysis_results = analysis_results or {}
        self.design_data = design_data or []
        self.response_column = response_column
        self.factors_to_plot = factors_to_plot
        self.hold_values: dict[str, Any] = hold_values or {}  # numbers, and labels
        # A block or a level that is a number is not a coded setting.
        levels = _merged(self, "factor_levels")
        _warn_of_uncoded_hold_values({name: at for name, at in self.hold_values.items() if name not in levels})
        self.highlight_significant = highlight_significant
        self.confidence_level = confidence_level
        self.factor_labels = factor_labels or {}
        self.model = model
        self.region = region
        self.extent = extent
        self.studentized = studentized

    @abstractmethod
    def to_spec(self) -> ChartSpec:
        """Build the backend-agnostic :class:`ChartSpec`.

        Returns
        -------
        ChartSpec
        """

    def to_plotly(self) -> dict[str, Any]:
        """Render to a Plotly figure dict.

        Returns
        -------
        dict
            Plotly figure dict (``data`` + ``layout``).
        """
        return PlotlyAdapter().render(self.to_spec())

    def to_echarts(self) -> dict[str, Any]:
        """Render to an ECharts option dict.

        Returns
        -------
        dict
            ECharts option dict.
        """
        return EChartsAdapter().render(self.to_spec())

    # ------------------------------------------------------------------
    # Convenience helpers for subclasses
    # ------------------------------------------------------------------

    def _get_region(self) -> DesignRegion | None:
        """Return the region as a :class:`DesignRegion`, or None without one.

        Returns
        -------
        DesignRegion or None

        Raises
        ------
        ValueError
            If the region is a mixture region: its proportions sum to 1, so it has no
            two factors to draw against each other with the others held.
        TypeError
            If the region is neither a ``DesignRegion`` nor its dict form.
        """
        from process_improve.experiments.region import DesignRegion  # noqa: PLC0415

        if self.region is None:
            return None
        if isinstance(self.region, DesignRegion):
            region = self.region
        elif isinstance(self.region, dict):
            region = DesignRegion.from_dict(self.region)
        else:
            raise TypeError(f"region must be a DesignRegion or its dict form, not {type(self.region).__name__}.")
        if region.kind != "box":
            raise ValueError(
                "A mixture region (or a mixture-process one) holds proportions that sum to 1, so it cannot be drawn "
                "over two factors with the others held; draw a box region of factor settings instead."
            )
        return region

    def _get_effects(self) -> dict[str, float]:
        """Extract effects dict from analysis results.

        Returns
        -------
        dict[str, float]
            Term name → effect value. Where Lenth's method rotated a non-orthogonal model's
            columns to orthogonal contrasts, those are the effects: its margins judge them,
            not the fitted coefficients, which are not separate estimates there.
        """
        lenth = self.analysis_results.get("lenth_method") or {}
        if lenth.get("contrasts") == "orthogonal":
            return {entry["term"]: entry["effect"] for entry in lenth["effects"]}
        return dict(self.analysis_results.get("effects", {}))

    def _get_coefficients(self) -> list[dict[str, Any]]:
        """Extract coefficient list from analysis results.

        Returns
        -------
        list[dict]
            Each dict has ``term``, ``coefficient``, ``p_value``, etc.
        """
        return list(self.analysis_results.get("coefficients", []))

    def _get_residual_diagnostics(self) -> dict[str, Any]:
        """Extract residual diagnostics from analysis results.

        Returns
        -------
        dict
            Keys: ``residuals``, ``fitted_values``, ``cooks_distance``,
            ``leverage``, etc.
        """
        return dict(self.analysis_results.get("residual_diagnostics", {}))

    def _get_lenth(self) -> dict[str, Any]:
        """Extract Lenth's method results from analysis results.

        Returns
        -------
        dict
            Keys: ``PSE``, ``ME``, ``SME``, ``effects`` list.
        """
        return dict(self.analysis_results.get("lenth_method", {}))

    def _label(self, factor: str) -> str:
        """Return a factor's full name from ``factor_labels``, or its own name without one."""
        return self.factor_labels.get(factor) or factor

    def _transformed_name(self) -> str | None:
        """Name the scale the model was fitted on, such as ``log(y)``, or None for a response as it was measured.

        A plot of a fit draws its predictions and residuals on that scale, and says so with this name.
        """
        name = str(self.response_column or self.analysis_results.get("response_name") or "response")
        label = transform_label(self.analysis_results.get("model_summary") or {}, name)
        return None if label == name else label

    def _has_a_result(self) -> np.ndarray:
        """Return, for each run of ``design_data``, whether a fit can rest on it: False where its result is missing.

        Every run counts when ``design_data`` has no column of the response, or no result at all.
        """
        frame = pd.DataFrame(self.design_data)
        name = self.response_column or self.analysis_results.get("response_name")
        given = frame[name].notna().to_numpy() if name in frame else np.zeros(len(frame), dtype=bool)
        return given if given.any() else np.ones(len(frame), dtype=bool)

    def _get_factor_names(self) -> list[str]:
        """Infer factor names from analysis results or design data.

        The response, and the columns that a generated design adds, are never factors: ``RunOrder``,
        ``Block`` and ``WholePlot``, and the pair of a design with two kinds of plot (``WholePlot`` and
        ``SubPlot``, or ``Row`` and ``Column``), as the analysis reads them.

        Returns
        -------
        list[str]
        """
        from process_improve.experiments.analysis import _bookkeeping_columns  # noqa: PLC0415

        not_factors = {self.response_column, *_bookkeeping_columns(pd.DataFrame(self.design_data))}

        # From model summary
        if "model_summary" in self.analysis_results:
            formula = self.analysis_results["model_summary"].get("formula", "")
            if "~" in formula:
                rhs = formula.split("~")[1].strip()
                import re  # noqa: PLC0415

                # Every name in the formula but a function's or a module's: C(...), np.log(...). A name that is no
                # column of the runs, nor a factor of the analysis, is not a factor either (SEC-33, #282).
                names = dict.fromkeys(re.findall(r"\b([A-Za-z_]\w*)\b(?!\s*[(.])", rhs))
                columns = self.design_data[0] if self.design_data else self.analysis_results.get("factor_names")
                return [name for name in names if name not in not_factors and (not columns or name in columns)]

        # From design data
        if self.design_data:
            return [name for name in self.design_data[0] if name not in not_factors]

        return []


class RandomEffectsOption:
    """The ``random_effects`` option of a plot drawn from a design's information matrix.

    Parameters
    ----------
    random_effects : mapping of str to float, or None
        For runs that share random effects, as ``evaluate_design(..., random_effects=...)`` takes
        them: each key a column of ``design_data`` that labels a run's group (``"WholePlot"`` for
        a split-plot design), each value that effect's variance over the run variance. The plot
        then uses ``X' V^-1 X`` in place of ``X'X``. Default None: the runs are independent.
    **kwargs
        The options of the plot.

    Raises
    ------
    TypeError
        If ``random_effects`` is not a mapping.
    """

    def __init__(self, *, random_effects: Mapping[str, float] | None = None, **kwargs: Any) -> None:  # noqa: ANN401
        super().__init__(**kwargs)
        if random_effects is not None and not isinstance(random_effects, Mapping):
            raise TypeError(f"random_effects must map a column to a variance ratio; got {random_effects!r}.")
        self.random_effects = dict(random_effects) if random_effects else None
