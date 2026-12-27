"""The worked numbers of the Tukey and Dunnett comparison in ``docs/user_guide/sensory_panel.rst``.

Each is computed here from the inputs the page states, by integration, and not with the package.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, optimize, stats

PAGE = Path(__file__).resolve().parent.parent / "docs" / "user_guide" / "sensory_panel.rst"

TREATMENTS = 4  # against one control
PANELISTS = 7
ERROR_DF = 30
MSE = 1.0


def dunnett_coverage(critical: float) -> float:
    """Return the chance that every treatment-minus-control t statistic lies within ``critical``.

    Given the control mean and the estimated standard deviation, the comparisons are independent, so the
    chance is a power of a normal probability, averaged over those two.
    """
    control, weight = np.polynomial.hermite_e.hermegauss(80)
    spread = np.linspace(1e-6, 3, 2001)[:, None]
    reach = np.sqrt(2) * critical * spread
    within = (stats.norm.cdf(control + reach) - stats.norm.cdf(control - reach)) ** TREATMENTS
    density = stats.chi.pdf(spread * np.sqrt(ERROR_DF), ERROR_DF) * np.sqrt(ERROR_DF)
    given_spread = within @ weight / np.sqrt(2 * np.pi)
    return float(integrate.simpson(given_spread * density[:, 0], x=spread[:, 0]))


def test_the_dunnett_and_tukey_cutoffs_are_the_ones_the_inputs_give() -> None:
    text = " ".join(PAGE.read_text(encoding="utf-8").split())
    worked = text[text.index("Worked numbers") : text.index("Post-hoc references")]
    assert "seven panelists each" in worked
    assert rf"\text{{MSE}}={MSE}` on :math:`\nu={ERROR_DF}`" in worked

    of_a_difference = np.sqrt(2 * MSE / PANELISTS)
    critical = optimize.brentq(lambda value: dunnett_coverage(value) - 0.95, 1, 5)
    q = stats.studentized_range.ppf(0.95, TREATMENTS + 1, ERROR_DF)
    dunnett, tukey = f"{critical * of_a_difference:.2f}", f"{q * np.sqrt(MSE / PANELISTS):.2f}"

    assert f"is about :math:`{critical:.2f}`" in worked
    assert rf":math:`{critical:.2f} \times {of_a_difference:.3f} = {dunnett}`" in worked
    assert rf"= {tukey}`" in worked
    assert re.findall(r"Dunnett \(cutoff ([\d.]+)\)", worked) == [dunnett]
    assert re.findall(r"lower bar \(([\d.]+)\)", worked) == [dunnett]
    assert re.findall(r"Tukey \(cutoff ([\d.]+)\)", worked) == [tukey]


def test_the_p_value_of_the_comparison_the_two_disagree_on() -> None:
    text = PAGE.read_text(encoding="utf-8")
    difference, printed = re.search(r"T3 - Control +([\d.]+) .*significant \(p=([\d.]+)\)", text).groups()
    p_value = 1 - dunnett_coverage(float(difference) / np.sqrt(2 * MSE / PANELISTS))
    assert float(printed) == pytest.approx(p_value, abs=0.005)
