"""What the color module says of its palettes for a reader with a color-vision deficiency, checked by simulation.

A color is taken to linear RGB, multiplied by the matrix of Machado, Oliveira and Fernandes (2009, "A
physiologically-based model for simulation of color vision deficiency", severity 1), and compared in CIELAB, where the
distance between two colors (CIE76) is about 2 when they can just be told apart side by side.
"""

from __future__ import annotations

import itertools

import numpy as np
import plotly.io as pio
import pytest

from process_improve.visualization import colors
from process_improve.visualization.themes import ensure_themes

MATRICES = {
    "normal": np.eye(3),
    "protanopia": np.array(
        [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]
    ),
    "deuteranopia": np.array(
        [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]
    ),
}
#: Linear sRGB to XYZ, and the white it is relative to (D65).
TO_XYZ = np.array(
    [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]]
)


def _lab(code: str, seen_with: str) -> np.ndarray:
    """Return a ``#rrggbb`` color in CIELAB, as a reader with this vision sees it."""
    srgb = np.array([int(code[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    seen = np.clip(MATRICES[seen_with] @ linear, 0, 1)
    ratio = TO_XYZ @ seen / TO_XYZ.sum(axis=1)
    x, y, z = np.where(ratio > (6 / 29) ** 3, np.cbrt(ratio), ratio / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.array([116 * y - 16, 500 * (x - y), 200 * (y - z)])


def _nearest(codes: list[str], seen_with: str) -> tuple[float, tuple[int, int]]:
    """Return the smallest distance between two different colors of a palette, and which two they are, from 1."""
    pairs = {
        (i + 1, j + 1): float(np.linalg.norm(_lab(a, seen_with) - _lab(b, seen_with)))
        for (i, a), (j, b) in itertools.combinations(enumerate(codes), 2)
        if a != b
    }
    pair = min(pairs, key=pairs.__getitem__)
    return pairs[pair], pair


def test_the_pairs_the_module_warns_of_are_the_closest_of_their_palettes() -> None:
    """The smallest distances: 9.3 between factors 1 and 9 as drawn, and 1.7 between 1 and 5 with deuteranopia."""
    factors = colors.FACTOR_COLORS
    assert _nearest(factors, "normal") == (pytest.approx(9.3, abs=0.1), (1, 9))
    assert _nearest(factors, "protanopia") == (pytest.approx(3.0, abs=0.1), (1, 9))
    assert _nearest(factors, "deuteranopia") == (pytest.approx(1.7, abs=0.1), (1, 5))
    traces = [colors.DOE_PALETTE[key] for key in ("primary", "secondary", "positive", "negative", "cumulative")]
    assert traces[:2] == [factors[0], factors[4]], "the same blue and violet"
    assert _nearest(traces, "deuteranopia") == (pytest.approx(1.7, abs=0.1), (1, 2))


def test_the_pairs_named_as_close_with_deuteranopia_are_all_that_are() -> None:
    """Closer than the 9.3 of the two blues as drawn: 1 and 5, 6 and 7, 8 and 10, 1 and 9, 4 and 10, 4 and 8."""
    factors = colors.FACTOR_COLORS
    as_drawn, _ = _nearest(factors, "normal")
    close = {
        (i + 1, j + 1)
        for (i, a), (j, b) in itertools.combinations(enumerate(factors), 2)
        if np.linalg.norm(_lab(a, "deuteranopia") - _lab(b, "deuteranopia")) < as_drawn
    }
    assert close == {(1, 5), (6, 7), (8, 10), (1, 9), (4, 10), (4, 8)}


def test_the_two_signs_stay_apart_by_less_with_protanopia() -> None:
    signs = [colors.DOE_PALETTE["positive"], colors.DOE_PALETTE["negative"]]
    apart = {vision: _nearest(signs, vision)[0] for vision in MATRICES}
    assert apart == pytest.approx({"normal": 116.5, "protanopia": 23.0, "deuteranopia": 41.2}, abs=0.1)


@pytest.mark.parametrize("vision", ["protanopia", "deuteranopia"])
def test_the_theme_s_palette_and_the_maps_stay_apart(vision: str) -> None:
    ensure_themes()
    assert _nearest(list(pio.templates["pi_journal"].layout.colorway), vision)[0] > 15
    for name, codes in {**colors.COLOR_MAPS, **colors.DIVERGING_COLOR_MAPS}.items():
        assert _nearest(codes, vision)[0] > 7, name
    for name, codes in colors.COLOR_MAPS.items():
        lightness = [_lab(code, vision)[0] for code in codes]
        assert lightness == sorted(lightness), f"{name}: each step up the map is lighter, whatever its hue"
