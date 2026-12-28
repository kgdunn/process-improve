"""Process Improvement using Data.

A Python package for multivariate data analysis, designed experiments, and
process monitoring. Companion to the online textbook
`Process Improvement using Data <https://learnche.org/pid>`_.

Subpackages
-----------
multivariate
    PCA, PLS, TPLS, MCUVScaler, and related plotting functions.
univariate
    Statistical metrics (t-value, confidence intervals, outlier detection).
experiments
    Designed experiments: designs, their analysis, and optimization.
monitoring
    Control charts (Shewhart, EWMA, CUSUM, and a robust Holt-Winters chart that
    blends Shewhart and CUSUM-like behavior) and process capability metrics.
batch
    Batch process data analysis.
sensory
    Descriptive panel data, product comparisons, and choice experiments.
chemistry
    Preprocessing of a product-by-compound block.
simulation
    Process simulators for practice and for tests.
regression
    Robust regression, least squares, and nonlinear least squares.
bivariate
    Elbow detection, intersection of two lines.
visualization
    General-purpose plotting utilities.
workbench
    Recipes, model variants and project files of a multivariate analysis.
review
    Checks and draws a review of a document about a designed experiment.
datasets
    Sample data sets, as files: no module to import.

(c) Kevin Dunn, 2010-2026. MIT License.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

from process_improve import _lazy
from process_improve.tool_spec import execute_tool_call, get_tool_specs

if TYPE_CHECKING:
    from process_improve.monitoring.control_charts import ControlChart
    from process_improve.monitoring.metrics import calculate_cpk
    from process_improve.multivariate.methods import PCA, PLS, MCUVScaler

    __version__: str

__all__ = [
    "PCA",
    "PLS",
    "ControlChart",
    "MCUVScaler",
    "calculate_cpk",
    "execute_tool_call",
    "get_tool_specs",
]

#: The names this package offers from its subpackages, and where each lives. They are imported when first asked
#: for (PEP 562), not when the package is: ``import process_improve`` then loads neither scikit-learn nor
#: statsmodels, which only some of the subpackages need (#1235).
_LAZY_NAMES = {
    "ControlChart": "process_improve.monitoring.control_charts",
    "calculate_cpk": "process_improve.monitoring.metrics",
    "PCA": "process_improve.multivariate.methods",
    "PLS": "process_improve.multivariate.methods",
    "MCUVScaler": "process_improve.multivariate.methods",
    "__version__": "process_improve._version",
}


def __getattr__(name: str) -> Any:  # noqa: ANN401 - a class, a function, a subpackage or a module
    """Import one of the package's lazy names, or one of its modules, the first time it is asked for."""
    if name in _LAZY_NAMES:
        value = getattr(_lazy.load(_LAZY_NAMES[name]), name)
        globals()[name] = value  # found in the package itself from here on
        return value
    return _lazy.submodule(__name__, name)


def __dir__() -> list[str]:
    return _lazy.listing(sys.modules[__name__], _LAZY_NAMES)
