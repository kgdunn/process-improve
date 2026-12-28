"""``process_improve.__version__`` names the release that computed a number (INF-13)."""

from __future__ import annotations

import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest

import process_improve
from tests.test_lazy_imports import fresh


def test_the_version_is_that_of_the_distribution_and_of_pyproject() -> None:
    pyproject = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    assert process_improve.__version__ == version("process-improve")
    assert process_improve.__version__ == pyproject["project"]["version"], "run `uv sync` after a new version"
    assert "__version__" in dir(process_improve)


def test_a_source_tree_that_was_never_installed_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> str:
        raise PackageNotFoundError(name)

    monkeypatch.setattr("process_improve._version.version", missing)  # the target, by name, imports the module
    assert process_improve._version._installed() == "(unreleased)"


@pytest.mark.slow
def test_the_version_is_read_when_it_is_asked_for_and_not_at_the_import() -> None:
    loaded = fresh(
        """
import sys
import process_improve

before = "process_improve._version" in sys.modules
process_improve.__version__
print(before, "process_improve._version" in sys.modules)
"""
    )
    assert loaded == "False True"
