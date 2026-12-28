"""Public API for DOE visualization (Tool 6).

:func:`visualize_doe` is the single entry point.  It dispatches to the
correct plot class, builds the ChartSpec IR, runs the requested backend
adapters, and returns a JSON-serializable dict.

:func:`main_effects_plot` is a convenience wrapper that accepts either
a fitted :class:`~process_improve.experiments.models.Model` or a
DataFrame, and returns a Plotly figure directly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pandas as pd

try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover - exercised via env-without-plotly
    from process_improve._extras import _MissingExtra

    go = _MissingExtra("plotly", "plotting")  # type: ignore[assignment]

if TYPE_CHECKING:
    from process_improve.experiments.models import Model
    from process_improve.experiments.region import DesignRegion


_BACKENDS = ("both", "plotly", "echarts")


def visualize_doe(  # noqa: PLR0913
    *,
    plot_type: str,
    analysis_results: dict[str, Any] | None = None,
    design_data: list[dict[str, Any]] | None = None,
    response_column: str | None = None,
    factors_to_plot: list[str] | None = None,
    hold_values: dict[str, bool | float | str] | None = None,
    highlight_significant: bool = True,
    confidence_level: float = 0.95,
    factor_labels: dict[str, str] | None = None,
    backend: str = "both",
    model: str | None = None,
    region: DesignRegion | dict[str, Any] | None = None,
    studentized: bool = False,
    **plot_options: Any,  # noqa: ANN401
) -> dict[str, Any]:
    """Generate a DOE visualization.

    Parameters
    ----------
    plot_type : str
        One of the supported DOE plot types (see
        :mod:`~process_improve.experiments.visualization.plots`).
    analysis_results : dict or None
        Output dict from :func:`analyze_experiment`.  Required for most
        plot types that need fitted model data. A plot of the fitted model draws it over the
        coded range of its factors, also when its coefficients are in actual units
        (``coding="actual"``); only ``"profiler"`` and the ``overlays`` of ``"contour"`` refuse those.
        ``"reference_distribution"`` takes the output of
        :func:`~process_improve.experiments.least_squares_means` instead. ``"overlay"``,
        ``"desirability_contour"`` and ``"profiler"`` take the output of
        :func:`~process_improve.experiments.optimize_responses` as it is: they mark the
        best settings, and take each response's limits from its goal (``"maximize"`` is
        bounded by ``low`` alone, ``"minimize"`` by ``high`` alone). ``"overlay"`` also
        takes ``{"optimization": {"responses": [...]}}``, each response a dict of its
        ``name``, its ``coefficients`` and the ``low`` and ``high`` it must be within,
        either of which may be left out. ``"design_points"`` takes the output of
        :func:`~process_improve.experiments.augment_design`, and tells its original runs
        from the runs it added.
    design_data : list[dict] or None
        Raw design matrix as a list of row-dicts.  Used when
        *analysis_results* is not provided (e.g. main-effects from raw
        data). Beside a fitted model the runs are marked: by ``"contour"`` at their
        settings of its two factors, by ``"surface_3d"`` at their measured response
        (the runs on the slice drawn only), and by ``"cube_plot"`` on the cube. The plots over
        the coded box of the factors take the runs coded, or in the factors' own units as they
        were analyzed: these are coded by the ranges in *analysis_results* or *region*. Without
        either, runs beyond 3 coded units warn.
    response_column : str or None
        Name of the response column in *design_data*.
    factors_to_plot : list[str] or None
        Subset of factors to display (2 for contour/interaction, 3 for ``"cube_plot"`` and
        ``"ternary"``).
    hold_values : dict or None
        Fixed values for factors not being plotted, in coded units (-1 to +1 over a
        factor's range; 0, the center, for a factor not named). A factor of labels is held at
        a label, and one not named is averaged over its levels, as the blocks are: ``Block`` is
        held at one of them. A number that is a label is that label. A value beyond 3 coded
        units warns: it reads as a value in actual units. With an optimizer's result,
        ``"overlay"`` and ``"desirability_contour"`` hold a factor not named at its best
        setting, and mark the best settings only on a slice they are on; ``"profiler"`` draws
        every trace through the best settings, or through a factor of labels' first level. For
        ``"ternary"`` they are the proportions of the components not drawn; one not named
        is held at the reference blend's.
    highlight_significant : bool
        Auto-highlight significant effects (Pareto / half-normal).
    confidence_level : float
        Confidence level for reference lines (default 0.95).
    factor_labels : dict or None
        Mapping ``{factor_symbol: full_name}`` used for axis labels and
        bar/legend entries (e.g. ``{"A": "Temperature [°C]"}``).
    backend : str
        ``"both"``, ``"plotly"``, or ``"echarts"``.
    model : str or None
        Model the design-quality plots (``"fds_plot"``, ``"power_curve"``,
        ``"prediction_variance"``) are computed for, as in
        :func:`~process_improve.experiments.evaluate_design`.  When *None*, the
        formula of *analysis_results* is used, else the richest of
        ``"quadratic"``, ``"interactions"`` and ``"main_effects"`` that the
        design can estimate.
    region : DesignRegion, dict or None
        The settings that can be run, as a
        :class:`~process_improve.experiments.region.DesignRegion` or its ``to_dict()``
        form; its factor ranges define the coded units. The ``"contour"`` and
        ``"prediction_variance"`` plots shade the settings it rules out (with the
        factors not plotted held at *hold_values*), and ``"surface_3d"`` leaves
        them out. ``"ternary"`` takes the region of a blend (mixture components with
        their bounds and any constraints): it draws the triangle from the lower bounds
        and marks the blends that cannot be run. ``"cox_trace"`` keeps its lines inside that
        region when *analysis_results* holds no effects, which come with lines of their own.
        The other plot types ignore it. With
        *None* the figures are those of the whole cube, or of the blends the runs span.
    studentized : bool
        With *True*, ``"residuals_vs_fitted"`` and ``"residuals_vs_order"`` draw each run's
        externally studentized residual in place of its residual: the residual over its own
        standard error, with the error standard deviation taken from the fit without that
        run. Two limits are drawn at ``1 - confidence_level``: the individual one, which a
        run named before the data were seen is beyond with that probability, and the
        simultaneous one (Bonferroni's), which one run or more is beyond with that
        probability at most. A run beyond a limit takes its color, and ``data["metadata"]``
        lists those runs. The other plot types ignore it.
    **plot_options
        The options that only some plot types take:

        - ``extent`` (float, or dict of one per factor): how far the grid of ``"contour"``,
          ``"surface_3d"``, ``"prediction_variance"``, ``"desirability_contour"`` and
          ``"overlay"`` reaches from the center, in coded units. By default each axis
          covers every run in *design_data*, and at least -1 to 1.
        - ``units`` (``"coded"`` or ``"actual"``), for ``"contour"``: the units its axes are
          drawn in. *hold_values* stay in coded units.
        - ``overlays``, for ``"contour"``: any of ``"stationary_point"`` and
          ``"canonical_axes"``, from the canonical analysis of a second-order model.
        - ``color_by``, for ``"design_points"``: the column of *design_data* whose values
          group the runs, such as ``"Block"``.
        - ``rank_by`` (``"t"`` or ``"effect"``), for ``"pareto"``: what its bars show and
          are ranked by. ``"t"`` is each effect over its standard error, with an individual
          and a simultaneous limit at *confidence_level*; ``"effect"`` is the size of each
          effect, with Lenth's margins when the analysis has them. By default ``"t"`` when
          the fit has a standard error for every effect and the analysis holds no
          ``"lenth_method"``, else ``"effect"``.
        - ``sigma_known`` (bool), for ``"power_curve"``: whether the analysis will be given
          sigma from past records. Each test then reads the normal, not the t, and needs no
          residual degrees of freedom, so a saturated design has a curve too.
        - ``random_effects`` (dict of column name to variance ratio), for ``"power_curve"``,
          ``"fds_plot"`` and ``"prediction_variance"``: the columns of *design_data* that
          label the groups of runs that share a random effect (``"WholePlot"`` for a
          split-plot design), each with its variance over the run variance (a generated
          design records its ratio in ``metadata["whole_plot_variance_ratio"]``). Name every
          column of plots, ``WholePlot`` and ``SubPlot`` or ``Row`` and ``Column``: one that is not
          named is no factor either, and the runs are taken as independent over it. The plot
          then uses ``X' V^-1 X`` in place of ``X'X``, as ``evaluate_design(..., random_effects=...)`` does.

    Returns
    -------
    dict[str, Any]
        Keys: ``plot_type``, ``title``, ``plotly`` (Plotly figure dict),
        ``echarts`` (ECharts option dict), ``data`` (raw computed data: each panel's layers
        with their rows, and the ``grid`` of ``x``, ``y`` and ``z`` of a layer that is a surface; see
        :meth:`~process_improve.visualization.spec.ChartSpec.to_data_dict`).

    Raises
    ------
    ValueError
        If *backend* is not one of ``"both"``, ``"plotly"`` or ``"echarts"``.
    TypeError
        If *plot_options* holds an option the plot type does not take.
    """
    from process_improve.experiments.visualization.plots.registry import create_plot  # noqa: PLC0415

    if backend not in _BACKENDS:
        raise ValueError(f"backend must be one of {', '.join(map(repr, _BACKENDS))}; got backend={backend!r}.")

    plot = create_plot(
        plot_type=plot_type,
        analysis_results=analysis_results,
        design_data=design_data,
        response_column=response_column,
        factors_to_plot=factors_to_plot,
        hold_values=hold_values,
        highlight_significant=highlight_significant,
        confidence_level=confidence_level,
        factor_labels=factor_labels,
        model=model,
        region=region,
        studentized=studentized,
        **plot_options,
    )

    spec = plot.to_spec()

    result: dict[str, Any] = {
        "plot_type": plot_type,
        "title": spec.title,
        "data": spec.to_data_dict(),
    }

    if backend in ("both", "plotly"):
        result["plotly"] = plot.to_plotly()
    else:
        result["plotly"] = None

    if backend in ("both", "echarts"):
        result["echarts"] = plot.to_echarts()
    else:
        result["echarts"] = None

    return result


def main_effects_plot(
    model_or_data: Model | pd.DataFrame,
    response_column: str | None = None,
    factors_to_plot: list[str] | None = None,
    *,
    factor_labels: dict[str, str] | None = None,
) -> go.Figure:
    """Generate a main-effects plot from a fitted model or a design DataFrame.

    For each factor, the mean response at every observed level is drawn
    as a line, in a panel of its own with the runs behind it, its levels
    as categories, and the response axis shared with the other panels.
    In a balanced design a flat line indicates no main effect and a steep
    line a strong one; a panel whose averages also hold other factors'
    effects, as after a lost run, names those factors under its axis.
    The grand mean is shown as a horizontal dotted reference line.
    A panel whose middle average holds other factors' squares or
    interactions (a definitive screening or central composite design) is
    marked with an asterisk: a bend there need not be that factor's own.

    Parameters
    ----------
    model_or_data : Model or pandas.DataFrame
        Either a fitted ``Model`` returned by
        :func:`~process_improve.experiments.models.lm`, or a DataFrame
        containing one column per factor plus a response column.
    response_column : str, optional
        Name of the response column.  Required when *model_or_data* is
        a DataFrame; ignored (and inferred from the model formula) when
        a fitted ``Model`` is supplied.
    factors_to_plot : list of str, optional
        Subset of factors to display.  By default all main-effect
        factors are shown - for a ``Model`` these are the level-1
        factors from the formula; for a DataFrame they are all columns
        other than *response_column*.
    factor_labels : dict, optional
        Mapping ``{factor_symbol: full_name}`` used for legend entries
        (e.g. ``{"A": "Temperature [°C]"}``).

    Returns
    -------
    plotly.graph_objects.Figure
        Plotly figure ready for display or further customization.

    Examples
    --------
    From a fitted model::

        from process_improve.experiments import c, gather, lm, main_effects_plot
        A = c(-1, +1, -1, +1)
        B = c(-1, -1, +1, +1)
        y = c(52, 74, 62, 80, name="y")
        expt = gather(A=A, B=B, y=y)
        model = lm("y ~ A + B", expt)
        fig = main_effects_plot(model)

    From a raw DataFrame::

        fig = main_effects_plot(df, response_column="yield")

    See Also
    --------
    visualize_doe : General DOE plotting entry point.
    """
    from process_improve.experiments.models import Model as _Model  # noqa: PLC0415

    if isinstance(model_or_data, _Model):
        df = pd.DataFrame(model_or_data.data).copy()
        response_column = model_or_data.get_response_name()
        if factors_to_plot is None:
            factors_to_plot = model_or_data.get_factor_names(level=1)
    elif isinstance(model_or_data, pd.DataFrame):
        if response_column is None:
            raise ValueError(
                "response_column must be provided when passing a DataFrame.",
            )
        df = pd.DataFrame(model_or_data).copy()
    else:
        raise TypeError(
            f"model_or_data must be a fitted Model or a pandas DataFrame; got {type(model_or_data).__name__}.",
        )

    if response_column not in df.columns:
        raise ValueError(
            f"response_column {response_column!r} not found in data columns: {list(df.columns)}.",
        )

    design_data = cast("list[dict[str, Any]]", df.to_dict(orient="records"))

    result = visualize_doe(
        plot_type="main_effects",
        design_data=design_data,
        response_column=response_column,
        factors_to_plot=factors_to_plot,
        factor_labels=factor_labels,
        backend="plotly",
    )
    return go.Figure(result["plotly"])
