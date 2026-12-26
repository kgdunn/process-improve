"""Where the page takes a noise, and what asks each whether it is only rounding (WEB1-11, #1975).

Results a model fits exactly leave residuals of rounding, and a standard error, an interval, a t or a p made from them
means nothing. Two lists hold where the page's own Python code gets one: the calls of the library's functions that
estimate a noise (:data:`ESTIMATES`), and the fits and critical values it works out itself (:data:`DIRECT`). Each
function is listed with how many such calls it makes and what asks them, so a new call fails here until someone has
said what asks it, in a function that is listed as in one that is not.

What this does not see: whether what is listed does ask (``test_exact_fit.py`` checks replies), and a noise made in
some other way, as by a sum of squares written out by hand.
"""

from __future__ import annotations

import ast
from collections import Counter

import pytest

from tests.web._support import WEB

#: The library's functions that estimate a noise: the calls in each place, and what asks whether it is rounding.
ESTIMATES = {
    "analyze_experiment": {
        "_analyzed": (1, "every least-squares fit of the page: _noise_judged"),
        "_glm_analysis": (1, "the library's own guard: an exact fit has no dispersion, or is refused as separated"),
        "_split_tests": (1, "_agree_in_plots"),
        "_split_plot": (1, "_agree_in_plots, and the ordinary fit's no_noise in _judged"),
        "_diagnostics": (1, "the fit's no_noise"),
        "_box_cox_hint": (1, "the library's own guard: no power is chosen from residuals of rounding"),
        "_saturated": (1, "_rounding, of Lenth's pseudo standard error"),
        "_add_true_values": (1, "no noise is read: the coefficients of a process without noise"),
        "plots": (1, "no noise is read: the effects drawn with the margins of _saturated"),
        "simpler_model": (1, "the fit's no_noise: refused"),
    },
    "analyze_functional_experiment": {"functional": (1, "bootstrap bands of the runs' own curves, not a fitted noise")},
    "recommend_next_step": {"_next_step": (1, "_noise_asked, of each model whose noise it speaks of")},
    "suggest_next_runs": {
        "suggest_runs": (1, "the noise of a Gaussian process is a parameter it estimates, not a residual")
    },
    "feasible_region": {
        "specification": (1, "_FittedModel's mse"),
        "_blend_specification": (1, "_FittedModel's mse"),
    },
    "ttest_independent": {"_difference": (1, "exact, by _rounding in _comparison")},
    "ttest_paired": {"_paired_difference": (1, "exact, by _rounding in _comparison")},
}

#: What the page works out itself: least-squares fits, and the critical values and p-values of a distribution.
DIRECT = {
    "lstsq": {
        "_agree_in_plots": (1, "_rounding, of the largest residual"),
        "_sse": (1, "exact, which _grouped_anova is told"),
        "_left_beside": (1, "no result is fitted: a column of the model on the others"),
        "_shift_left": (1, "no result is fitted: the blocks on the model"),
        "_without_block_shifts": (2, "no noise is read: the shifts between the blocks"),
        "_shifts_known_roughly": (1, "_rounding"),
    },
    "_critical_t": {
        "_level": (1, "_std_dev, zero where the results of a level agree"),
        "_shifts_known_roughly": (1, "_rounding"),
    },
    "ppf": {
        "_critical_t": (1, "its callers, above"),
        "_diagnostics": (1, "the fit's no_noise: no run is judged by it"),
        "_FittedModel": (2, "its mse, which _noise_judged takes out"),
        "_group_power": (1, "no result is read: the power of a design"),
        "functional": (2, "bootstrap bands of the runs' own curves, not a fitted noise"),
    },
    "sf": {
        "_grouped_anova": (1, "exact, which takes every test out"),
        "_several_levels": (2, "exact, by _rounding in _comparison"),
        "_group_power": (1, "no result is read: the power of a design"),
    },
    # A model of statsmodels or scikit-learn fitted here, past the library.
    **{name: {} for name in ("ols", "OLS", "wls", "WLS", "glm", "GLM", "mixedlm", "MixedLM", "fit", "polyfit")},
    # The rest of a scipy distribution, and its tests of results.
    **{name: {} for name in ("cdf", "isf", "ttest_ind", "ttest_rel", "ttest_1samp", "f_oneway", "linregress")},
}


def calls(source: str) -> dict[str, dict[str, int]]:
    """Return how many calls of each listed name each function or class of a module makes."""
    found: dict[str, Counter[str]] = {name: Counter() for name in (*ESTIMATES, *DIRECT)}
    for place in ast.parse(source).body:
        for node in ast.walk(place):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "attr", getattr(node.func, "id", None))
                if name in found:
                    found[name][getattr(place, "name", "the module")] += 1
    return {name: dict(places) for name, places in found.items()}


@pytest.fixture(scope="module")
def page_code() -> str:
    return (WEB / "bootstrap.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("name", [*ESTIMATES, *DIRECT])
def test_each_place_that_takes_a_noise_is_listed_with_what_asks_whether_it_is_rounding(page_code, name):
    listed = (ESTIMATES | DIRECT)[name]
    assert calls(page_code)[name] == {place: count for place, (count, _) in listed.items()}


@pytest.mark.parametrize(
    ("name", "place", "added"),
    [
        ("analyze_experiment", "_saturated", "doe.analyze_experiment(coded, y)"),
        ("lstsq", "_level", "np.linalg.lstsq(values, values)"),
        ("ols", "_level", "smf.ols('y ~ x', values).fit()"),
    ],
    ids=["a second call in a listed function", "a fit by hand", "a statsmodels fit"],
)
def test_a_call_that_nothing_asks_is_found(page_code, name, place, added):
    """Each was passed over while the test listed the functions alone."""
    tree = ast.parse(page_code)
    function = next(node for node in tree.body if getattr(node, "name", None) == place)
    function.body.append(ast.parse(added).body[0])
    before = calls(page_code)[name].get(place, 0)
    assert calls(ast.unparse(tree))[name][place] == before + 1
