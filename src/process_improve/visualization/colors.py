"""DOE color palettes shared across both backends.

Provides consistent colors for all DOE plot types, for a white background.

The maps of a surface, :data:`COLOR_MAPS` and :data:`DIVERGING_COLOR_MAPS`, read for a
reader who does not tell red from green. The colors of separate things do not all:

- :data:`FACTOR_COLORS`: the first and the fifth, blue and violet, are all but one color to a
  reader with deuteranopia, and the first and the ninth, blue and indigo, are close for every reader.
  With deuteranopia four more pairs are closer than those two blues are to a reader who sees every
  color: the sixth and the seventh (pink and teal), the eighth and the tenth (orange and lime), and
  the fourth (amber) with the eighth and with the tenth.
- :data:`DOE_PALETTE`: so are ``"primary"`` and ``"secondary"``, which are those same blue and violet.
  ``"positive"`` and ``"negative"``, a green and a red, stay apart, by much less with protanopia.

A plot that sets one of these pairs side by side needs a second cue, such as a dash or a symbol.
The ``pi_journal`` theme's colors, which a trace takes when none is set for it, are the Okabe-Ito
palette and stay apart for these readers; the plots of designed experiments set their own.
``tests/test_palettes_under_color_deficiency.py`` holds the distances, by simulation.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Core palette
# ---------------------------------------------------------------------------

#: Primary palette for DOE visualizations.
DOE_PALETTE: dict[str, str] = {
    "primary": "#2563EB",  # Main lines, bars
    "secondary": "#7C3AED",  # Secondary traces
    "positive": "#059669",  # Positive effects
    "negative": "#DC2626",  # Negative effects
    "neutral": "#6B7280",  # Non-significant
    "threshold_me": "#F59E0B",  # Margin of error line
    "threshold_sme": "#DC2626",  # Simultaneous ME line
    "grid": "#E5E7EB",  # Grid lines
    "background": "#FFFFFF",  # Background
    "zero_line": "#9CA3AF",  # Zero / reference line
    "cumulative": "#F97316",  # Cumulative % line (Pareto)
}

# ---------------------------------------------------------------------------
# Factor colors (up to 10 factors)
# ---------------------------------------------------------------------------

#: Distinct colors for individual factors in main-effects / interaction.
FACTOR_COLORS: list[str] = [
    "#2563EB",  # blue
    "#DC2626",  # red
    "#059669",  # green
    "#F59E0B",  # amber
    "#7C3AED",  # violet
    "#EC4899",  # pink
    "#14B8A6",  # teal
    "#F97316",  # orange
    "#6366F1",  # indigo
    "#84CC16",  # lime
]

# ---------------------------------------------------------------------------
# Contour / surface color scales
# ---------------------------------------------------------------------------

#: The Scientific colour maps a surface is drawn in (Crameri, F., 2018, Scientific colour maps, Zenodo,
#: doi:10.5281/zenodo.1243862; MIT license, copyright (c) Fabio Crameri): nine colors each, sampled evenly along
#: the map, dark for one end and light for the other. They are even to the eye, so a step in the color is a step
#: in the value, and a reader who does not tell red from green reads them, as does a print in gray. ``devon`` and
#: ``grayC`` end in white, which a page is, so they are sampled along their first nine tenths; ``grayC`` begins in
#: black, darker than a dark page (#141517), so it is sampled from 6% of the way, where it is the page's own gray.
COLOR_MAPS: dict[str, list[str]] = {
    "batlow": ["#011959", "#114360", "#226061", "#4d734d", "#828231", "#c09036", "#f29d6d", "#fdb4b6", "#faccfa"],
    "devon": ["#2c1a4c", "#293467", "#275186", "#376aae", "#6583d2", "#9b9ce8", "#bbb5f1", "#d2cef6", "#eae8fb"],
    "lajolla": ["#191900", "#372411", "#67342a", "#a64644", "#d9604e", "#e58851", "#edae54", "#f7da74", "#fffecb"],
    "grayC": ["#131313", "#2f2f2f", "#474747", "#5e5e5e", "#747474", "#898989", "#a0a0a0", "#bbbbbb", "#dcdcdc"],
}

#: The map a surface is drawn in unless another is asked for.
DEFAULT_COLOR_MAP = "batlow"


def colorscale(name: str = DEFAULT_COLOR_MAP, *, dark_page: bool = False) -> list[list[float | str]]:
    """Return one of :data:`COLOR_MAPS` as a Plotly color scale, a low value fading into the page.

    Parameters
    ----------
    name : str
        A key of :data:`COLOR_MAPS`.
    dark_page : bool
        Whether the figure is on a dark page. A low value is then the map's dark end; on a light page, the
        default, it is the light end.

    Returns
    -------
    list of [float, str]
        The color at each of nine evenly spaced fractions from 0 to 1.
    """
    if name not in COLOR_MAPS:
        raise ValueError(f"Unknown color map {name!r}: choose one of {', '.join(COLOR_MAPS)}.")
    colours = COLOR_MAPS[name] if dark_page else COLOR_MAPS[name][::-1]
    return [[i / (len(colours) - 1), colour] for i, colour in enumerate(colours)]


#: The Scientific colour maps for a value that has a sign, such as a correlation from -1 to +1 (Crameri, 2018, as
#: above): nine colors each, blue for the negative end and red for the positive. ``vik`` is near white at zero, for
#: a light page; ``berlin`` is near black at zero, for a dark one, where a white zero would glare.
DIVERGING_COLOR_MAPS: dict[str, list[str]] = {
    "vik": ["#001261", "#034481", "#307da6", "#94bed2", "#ece5e0", "#dbaa8d", "#c27041", "#912d06", "#590008"],
    "berlin": ["#9eb0ff", "#519fd3", "#286886", "#14303e", "#190c09", "#411201", "#7d341e", "#be6f63", "#ffadad"],
}


def diverging_colorscale(*, dark_page: bool = False) -> list[list[float | str]]:
    """Return the Plotly color scale for a value with a sign, zero fading into the page.

    Parameters
    ----------
    dark_page : bool
        Whether the figure is on a dark page: ``berlin`` then, whose zero is near black, and ``vik`` on a light
        page, the default, whose zero is near white.

    Returns
    -------
    list of [float, str]
        The color at each of nine evenly spaced fractions from 0, the most negative value, to 1, the most
        positive; 0.5 is zero.
    """
    colours = DIVERGING_COLOR_MAPS["berlin" if dark_page else "vik"]
    return [[i / (len(colours) - 1), colour] for i, colour in enumerate(colours)]


#: Plotly-style continuous color scale for contour and surface plots: batlow, light for low and dark for high.
SURFACE_COLORSCALE: list[list[float | str]] = colorscale()

#: ECharts-compatible color stops (same hues as Plotly scale).
ECHARTS_VISUAL_MAP_COLORS: list[str] = [str(colour) for _, colour in SURFACE_COLORSCALE]

# ---------------------------------------------------------------------------
# Diagnostic plot colors
# ---------------------------------------------------------------------------

#: Colors specifically for residual diagnostic plots.
DIAGNOSTIC_COLORS: dict[str, str] = {
    "residual": "#2563EB",
    "fitted_line": "#DC2626",
    "reference_line": "#9CA3AF",
    "high_leverage": "#F59E0B",
    "high_cooks": "#DC2626",
    "normal_line": "#059669",
    "confidence_band": "rgba(37, 99, 235, 0.15)",
}

# ---------------------------------------------------------------------------
# Desirability color scale: the default map, light for d = 0 (worst) and dark for d = 1 (best). It was red, amber
# and green, which a reader who does not tell red from green cannot read.
# ---------------------------------------------------------------------------

DESIRABILITY_COLORSCALE: list[list[float | str]] = colorscale()

# ---------------------------------------------------------------------------
# Sweet-spot fill: a translucent green, laid behind overlaid response contours
# over the settings where every response is within specification.
# ---------------------------------------------------------------------------

SWEET_SPOT_FILL: str = "rgba(5, 150, 105, 0.35)"

# ---------------------------------------------------------------------------
# Settings that cannot be run: a translucent gray laid over a contour plot where
# the limits on the settings rule a point out, so the response stays readable
# beneath it and the settings that can be run are left clear.
# ---------------------------------------------------------------------------

CANNOT_RUN_FILL: str = "rgba(75, 85, 99, 0.45)"

# ---------------------------------------------------------------------------
# Font stacks (shared by the registered Plotly base themes)
# ---------------------------------------------------------------------------

#: Serif stack - used by the Tufte theme.
FONT_SERIF: str = "Georgia, 'Times New Roman', serif"

#: Modern sans stack - used by the process-improve brand theme.
FONT_SANS: str = "Inter, 'Helvetica Neue', Arial, sans-serif"

#: Heavy sans stack - used by the Economist theme.
FONT_SANS_HEAVY: str = "Verdana, Arial, sans-serif"

#: Compact sans stack - used by the scientific-journal theme.
FONT_SANS_COMPACT: str = "Helvetica, Arial, sans-serif"
