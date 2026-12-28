"""Raincloud plot.

A raincloud combines three complementary views of a distribution in one
figure: a one-sided violin (the density "cloud"), a boxplot (the quartiles, with
whiskers to the last value within 1.5 interquartile ranges of them), and the
jittered raw observations (the "rain"). It is drawn with Plotly so it inherits
the package's registered base theme, and Plotly works out the cloud and the box
(see :func:`raincloud`).
"""

from __future__ import annotations

import pandas as pd

from process_improve._extras import _MissingExtra, require_extra

try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover - exercised via env-without-plotly
    go = _MissingExtra("plotly", "plotting")  # type: ignore[assignment]


def raincloud(
    data: pd.DataFrame | pd.Series,
    value: str | None = None,
    group: str | None = None,
    *,
    title: str = "",
    orientation: str = "h",
    template: str | None = None,
) -> go.Figure:
    """Draw a raincloud plot.

    Parameters
    ----------
    data : pandas.DataFrame or pandas.Series
        The data to plot. A Series is treated as a single, ungrouped sample.
    value : str or None
        Name of the numeric column in ``data`` to plot. Required when ``data``
        is a DataFrame.
    group : str or None
        Optional name of a categorical column; one raincloud is drawn per
        unique group value.
    title : str, optional
        Figure title.
    orientation : {"h", "v"}, optional
        ``"h"`` draws horizontal rainclouds (the default and usual
        orientation); ``"v"`` draws them vertically.
    template : str or None, optional
        Plotly template name applied to the figure. When ``None`` (the default),
        no template is set and plotly's active default applies.

    Returns
    -------
    plotly.graph_objects.Figure
        A figure with one :class:`plotly.graph_objects.Violin` trace per group,
        each showing the density cloud, the box, and the jittered raw points.

    Notes
    -----
    The figure holds the values, and Plotly works out the rest when it draws them, by its defaults:

    - **The cloud** is a kernel density estimate with a Gaussian kernel. Its bandwidth is Silverman's rule of
      thumb, ``1.059 min(s, IQR / 1.349) n^(-1/5)``, and it runs two bandwidths past the smallest and the largest
      value (``spanmode="soft"``). So the cloud of a quantity that cannot be negative can reach below zero, and one
      of a few values is mostly the kernel's shape. ``fig.update_traces(bandwidth=..., spanmode="hard")`` sets the
      bandwidth and ends the cloud at the values.
    - **The box** runs from the first to the third quartile with a line at the median, and another at the
      mean. The quartiles are interpolated between the ordered values, the ``i``-th of ``n`` at the fraction
      ``(i - 1/2) / n`` (``numpy.percentile(..., method="hazen")``). A whisker ends at the last value within 1.5
      interquartile ranges of the box, which is not the minimum or the maximum when a value lies beyond it.
    - **The rain** is every value that is not missing.

    Examples
    --------
    >>> raincloud(df, value="yield", group="reactor")
    >>> raincloud(pd.Series([4.1, 4.4, 4.6, 4.9, 5.0, 5.2, 5.3, 5.8, 6.1, 7.4], name="yield"))
    """
    # Check the optional dependency at the entry point so callers get the
    # DOCUMENTED "install the extra" ImportError. Without this, the missing
    # plotly only surfaced later as an AttributeError from the module stub
    # (whose __getattr__ must raise AttributeError per the data model), so
    # `except ImportError:` around an optional plotting path never caught it.
    if isinstance(go, _MissingExtra):
        raise require_extra("plotly", "plotting")
    if orientation not in ("h", "v"):
        raise ValueError(f"orientation must be 'h' or 'v', got {orientation!r}.")

    if isinstance(data, pd.Series):
        column = value or (str(data.name) if data.name is not None else "value")
        frame = data.to_frame(name=column)
        value = column
    else:
        if value is None:
            raise ValueError("`value` (the numeric column name) is required when `data` is a DataFrame.")
        frame = data

    if group is None:
        groups: list[tuple[str, pd.Series]] = [("", frame[value])]
    else:
        groups = [(str(name), sub[value]) for name, sub in frame.groupby(group, sort=False)]

    fig = go.Figure()
    for name, series in groups:
        values = series.dropna()
        # A one-sided violin is the "cloud"; box_visible adds the box; and
        # points="all" with an offset draws the jittered raw "rain".
        violin_axis = {"x": values} if orientation == "h" else {"y": values}
        fig.add_trace(
            go.Violin(
                name=name,
                side="positive",
                box_visible=True,
                meanline_visible=True,
                points="all",
                jitter=0.3,
                pointpos=-0.9,
                **violin_axis,
            )
        )

    fig.update_layout(title=title, showlegend=group is not None)
    if template is not None:
        fig.update_layout(template=template)
    return fig
