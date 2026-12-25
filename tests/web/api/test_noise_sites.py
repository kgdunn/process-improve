"""Where the page takes a noise from the library, and what asks each whether it is only rounding (WEB1-11, #1975).

Results a model fits exactly leave residuals of rounding, and a standard error, an interval, a t or a p made from them
means nothing. The page's own fits are all made by ``_analyzed``, which asks. A new call of a library function that
estimates a noise fails here until it is made there, or is listed with what asks it.
"""

from __future__ import annotations

import ast

import pytest

from tests.web._support import WEB

#: The library's functions that estimate a noise, and what asks each place that calls one whether it is rounding.
ESTIMATES = {
    "analyze_experiment": {
        "_analyzed": "every least-squares fit of the page: _noise_judged",
        "_glm_analysis": "the library's own guard: an exact fit has no dispersion, or is refused as separated",
        "_split_tests": "_agree_in_plots",
        "_split_plot": "_agree_in_plots, and the ordinary fit's no_noise in _judged",
        "_diagnostics": "the fit's no_noise",
        "_box_cox_hint": "the library's own guard: no power is chosen from residuals of rounding",
        "_saturated": "_rounding, of Lenth's pseudo standard error",
        "_add_true_values": "no noise is read: the coefficients of a process without noise",
        "plots": "no noise is read: the effects drawn with the margins of _saturated",
        "simpler_model": "the fit's no_noise: refused",
    },
    "analyze_functional_experiment": {"functional": "bootstrap bands of the runs' own curves, not a fitted noise"},
    "recommend_next_step": {"_next_step": "_noise_asked, of each model whose noise it speaks of"},
    "suggest_next_runs": {
        "suggest_runs": "the noise of a Gaussian process is a parameter it estimates, not a residual"
    },
    "feasible_region": {"specification": "_FittedModel's mse", "_blend_specification": "_FittedModel's mse"},
    "ttest_independent": {"_difference": "exact, by _rounding in _comparison"},
    "ttest_paired": {"_paired_difference": "exact, by _rounding in _comparison"},
}


def calls() -> dict[str, set[str]]:
    """Return the functions of ``web/bootstrap.py`` that call each of :data:`ESTIMATES`."""
    found: dict[str, set[str]] = {name: set() for name in ESTIMATES}
    tree = ast.parse((WEB / "bootstrap.py").read_text(encoding="utf-8"))
    for function in tree.body:
        for node in ast.walk(function):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "attr", getattr(node.func, "id", None))
                if name in found:
                    found[name].add(getattr(function, "name", "the module"))
    return found


@pytest.mark.parametrize("name", ESTIMATES)
def test_each_place_that_takes_a_noise_from_the_library_asks_whether_it_is_rounding(name):
    assert calls()[name] == set(ESTIMATES[name])
