"""Every public name of the package is in the API reference, or is left out of it on purpose.

A public name is one that a subpackage's ``__all__`` lists. The directives of the pages under
``docs/api/`` are read as Sphinx's autodoc reads them: ``docs/conf.py`` turns ``members`` on, so an
``automodule`` stands for the module's ``__all__``, or for the names it defines, whichever names its
own ``:members:`` lists; data without a ``#:`` comment is not rendered and takes an ``autodata``.
"""

from __future__ import annotations

import importlib
import pkgutil
import re
from pathlib import Path

import pytest

pytest.importorskip("sphinx", reason="run `uv sync --dev` to build and test the docs")
from sphinx.pycode import ModuleAnalyzer

import process_improve

pytestmark = pytest.mark.slow

API_PAGES = Path(__file__).resolve().parent.parent / "docs" / "api"
SUBPACKAGES = [module.name for module in pkgutil.iter_modules(process_improve.__path__) if module.ispkg]

#: A directive, and the indented options under it.
DIRECTIVE = re.compile(r"^\.\. (auto\w+|module|currentmodule):: *(\S+)\n((?:[ \t]+\S.*\n)*)", re.MULTILINE)

#: Public names the reference leaves out on purpose, by subpackage.
LEFT_OUT: dict[str, set[str]] = {
    # The value of each is listed in THEME_NAMES; THEME_JOURNAL is documented as DEFAULT_THEME.
    "visualization": {"THEME_BRAND", "THEME_ECONOMIST", "THEME_TUFTE"},
}


def _members(module_name: str, options: str) -> list[object]:
    """Return the objects that an ``automodule`` directive documents."""
    if ":no-members:" in options:
        return []
    module = importlib.import_module(module_name)
    commented = {name for scope, name in ModuleAnalyzer.for_module(module_name).find_attr_docs() if not scope}
    defined = {name for name, value in vars(module).items() if getattr(value, "__module__", None) == module_name}
    names = set(getattr(module, "__all__", defined | commented))
    if excluded := re.search(r":exclude-members:(.*)", options):
        names -= set(re.findall(r"\w+", excluded[1]))
    values = {name: getattr(module, name) for name in names}
    return [value for name, value in values.items() if hasattr(value, "__module__") or name in commented]


def documented(page: str) -> list[object]:
    """Return the objects that the directives of a page document."""
    current, found = "", []
    for kind, target, options in DIRECTIVE.findall(page + "\n"):
        if kind in {"module", "currentmodule"}:
            current = target
        elif kind == "automodule":
            found += _members(target, options)
        else:
            path = target if target.startswith("process_improve.") else f"{current}.{target}"
            module_name, _, name = path.rpartition(".")
            found.append(getattr(importlib.import_module(module_name), name))
    return found


@pytest.fixture(scope="module")
def reference() -> list[object]:
    pages = [page.read_text(encoding="utf-8") for page in sorted(API_PAGES.glob("*.rst"))]
    return [value for page in pages for value in documented(page)]


@pytest.mark.parametrize("subpackage", SUBPACKAGES)
def test_every_public_name_is_in_the_api_reference(subpackage: str, reference: list[object]) -> None:
    package = importlib.import_module(f"process_improve.{subpackage}")
    listed = {id(value) for value in reference}
    missing = {name for name in getattr(package, "__all__", ()) if id(getattr(package, name)) not in listed}
    assert sorted(missing) == sorted(LEFT_OUT.get(subpackage, ()))
