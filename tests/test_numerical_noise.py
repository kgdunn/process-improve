"""Which warnings a caller of a tool, and a reader of the app, are spared: ``_warnings.is_numerical_noise``.

The numerical packages warn about arithmetic the library has already accounted for, a saturated fit's division
by zero say, and that is noise to a caller. They also warn that a fit stopped before it converged, or that a
matrix was solved near singularity, and nothing else in a result says so (INF-08 of #1977).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.integrate
import scipy.linalg
import scipy.optimize
import sklearn.exceptions
import statsmodels
from statsmodels.tools import sm_exceptions

import process_improve
from process_improve._warnings import NUMERICAL_PACKAGES, is_numerical_noise

_IN_NUMPY = str(Path(np.__file__).parent / "linalg" / "_linalg.py")
_IN_STATSMODELS = str(Path(statsmodels.__file__).parent / "base" / "model.py")
_IN_THE_LIBRARY = str(Path(process_improve.__file__).parent / "experiments" / "analysis.py")


@pytest.mark.parametrize("category", [RuntimeWarning, FutureWarning, UserWarning, sm_exceptions.ValueWarning])
def test_a_numerical_packages_own_arithmetic_and_advice_is_noise(category: type[Warning]) -> None:
    assert is_numerical_noise(_IN_NUMPY, category)
    assert is_numerical_noise(_IN_STATSMODELS, category)


@pytest.mark.parametrize(
    "category",
    [
        sm_exceptions.ConvergenceWarning,
        sm_exceptions.IterationLimitWarning,
        sm_exceptions.HessianInversionWarning,
        sm_exceptions.PerfectSeparationWarning,
        sm_exceptions.SingularMatrixWarning,
        sm_exceptions.CollinearityWarning,
        sklearn.exceptions.ConvergenceWarning,
        scipy.optimize.OptimizeWarning,
        scipy.linalg.LinAlgWarning,
        scipy.integrate.IntegrationWarning,
        np.exceptions.RankWarning,
    ],
)
def test_a_fit_that_stopped_short_or_a_matrix_near_singularity_is_not_noise(category: type[Warning]) -> None:
    assert not is_numerical_noise(_IN_STATSMODELS, category)
    assert not is_numerical_noise(_IN_NUMPY, type("TheirSubclass", (category,), {}))


def test_the_librarys_own_warnings_are_not_noise() -> None:
    assert not is_numerical_noise(_IN_THE_LIBRARY, RuntimeWarning)
    assert not is_numerical_noise("<string>", UserWarning)


def test_an_encoding_warning_is_noise_wherever_it_is_raised() -> None:
    assert is_numerical_noise(_IN_THE_LIBRARY, EncodingWarning)


@pytest.mark.parametrize("filename", ["numpy/_core/fromnumeric.py", "statsmodels/stats/stattools.py"])
def test_a_compiled_wheels_relative_file_name_is_its_packages(filename: str) -> None:
    """Pyodide's wheels hold compiled files, whose names start at the package: on factori.al every name is like this."""
    assert is_numerical_noise(filename, RuntimeWarning)
    assert not is_numerical_noise(filename, sm_exceptions.ConvergenceWarning)


@pytest.mark.parametrize("filename", ["numpy", "notes.py", "process_improve/experiments/analysis.py", ""])
def test_another_relative_file_name_is_not_a_numerical_packages(filename: str) -> None:
    assert not is_numerical_noise(filename, RuntimeWarning)


def test_a_folder_named_as_a_numerical_package_is_not_that_package(tmp_path: Path) -> None:
    """A checkout under ``.../pandas/`` is still the caller's own code: the installed package's folder counts."""
    for package in NUMERICAL_PACKAGES:
        assert not is_numerical_noise(str(tmp_path / package / "notes.py"), RuntimeWarning)
    assert is_numerical_noise(str(Path(pd.__file__).parent / "core" / "frame.py"), RuntimeWarning)
