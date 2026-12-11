"""``web/runtime.json``: the one record of what the page loads into Pyodide.

``web/worker.js`` reads it, the wasm tier's runner reads it, and CI reads the Pyodide release
from it, so the browser, the wasm tier and CI run one Python. Every package from PyPI is pinned:
a release there would otherwise change the page with no commit here.
"""

from __future__ import annotations

import importlib.util
import json
import re
from typing import TYPE_CHECKING

import pytest

from tests.web._support import ROOT, source

if TYPE_CHECKING:
    from types import ModuleType

RUNTIME = json.loads(source("runtime.json"))
#: Every package the pages take from PyPI: what a workbook is read and written with, and what a PDF is read with.
FROM_PYPI = [*RUNTIME["micropip"], *RUNTIME["reading"]]


#: The files that start Python in a worker: the module both pages share, and each page's worker.
STARTERS = ("python-boot.js", "worker.js", "mva/worker.js", "second-opinion/worker.js")


def test_the_workers_read_runtime_json_and_keep_no_copy_of_it():
    assert 'new URL("runtime.json", root)' in source("python-boot.js")
    # Two names are written out, each for what it does and not as a package to load: the installer, where it is
    # called, and the module by which the worker asks for what a model is fitted with (onDemand's table is keyed
    # by the names Python imports, bootstrap.py's ON_DEMAND).
    by_role = {"micropip", "statsmodels"}
    for file in STARTERS:
        starter = source(file)
        assert RUNTIME["pyodide"] not in starter, "no Pyodide release written out"
        for name in {*RUNTIME["packages"], *RUNTIME["fitting"], *FROM_PYPI} - by_role:
            assert f'"{name}"' not in starter, f"{name} is written out in {file}"


def test_what_a_model_is_fitted_with_is_left_out_of_the_start_and_named_apart():
    """The designed-experiments page is ready before it is in; the multivariate page fits from its first step."""
    assert RUNTIME["fitting"] == ["statsmodels", "scikit-learn"]
    assert not set(RUNTIME["fitting"]) & set(RUNTIME["packages"])
    # patsy imports packaging, which the Pyodide release lists as a dependency of statsmodels and not of patsy:
    # without it named, Python does not start. The wasm and live tiers are what see that; this says why it is there.
    assert "packaging" in RUNTIME["packages"]
    boot = source("python-boot.js")
    assert "const packages = fitting ? [...runtime.packages, ...runtime.fitting] : runtime.packages;" in boot
    assert "startPython(here, say, { mark })" in source("worker.js"), "the page's worker starts without it"
    assert 'provide("statsmodels", { quiet: true })' in source("worker.js"), "and fetches it once it is ready"
    assert "{ fitting: true }" in source("mva/worker.js")
    assert "{ fitting: true }" in source("second-opinion/worker.js"), "a review fits a model from its first call"


def test_both_pages_start_python_with_the_module_they_share():
    for file in ("worker.js", "mva/worker.js", "second-opinion/worker.js"):
        assert re.search(r'import \{[^}]*\bstartPython\b[^}]*\} from "(\.\.?)/python-boot\.js";', source(file)), file


def test_the_distribution_is_a_folder_of_the_release_on_the_cdn():
    """``pyc`` is the release with its Python compiled to bytecode already; ``full`` is the release as it is."""
    assert RUNTIME["distribution"] in {"pyc", "full"}
    assert "/${runtime.distribution}/" in source("python-boot.js")
    assert re.fullmatch(r"3\.\d+", RUNTIME["python"]), "the Python that release runs, which the build compiles for"


def test_the_pyodide_release_is_an_exact_version():
    assert re.fullmatch(r"\d+\.\d+\.\d+", RUNTIME["pyodide"])


def test_every_package_from_pypi_is_pinned_to_one_version():
    """The packages the Pyodide release lacks; its own (``packages``) are fixed by the release."""
    assert RUNTIME["micropip"], "openpyxl reads and writes the workbooks"
    assert RUNTIME["reading"], "pypdf reads a report that is a PDF, on the review page"
    for requirement in FROM_PYPI:
        assert re.fullmatch(r"[\w.-]+==[\w.]+", requirement), requirement


def test_no_package_is_loaded_both_from_the_release_and_from_pypi():
    from_pypi = {r.split("==")[0].lower().replace("_", "-") for r in FROM_PYPI}
    assert not from_pypi & {p.lower() for p in [*RUNTIME["packages"], *RUNTIME["fitting"]]}


def test_the_wasm_runner_reads_runtime_json_and_installs_by_the_worker_s_own_table():
    runner = (ROOT / "tests" / "web" / "wasm" / "runner.mjs").read_text(encoding="utf-8")
    assert "packages: runtime.packages," in runner, "it starts with what the page starts with"
    assert "runtime.distribution" in runner
    assert "provider(pyodide, glue, onDemand(runtime, manifest), aside)" in runner
    assert "runtime.fitting" not in runner, "what a model is fitted with comes when a call lacks it, as on the page"


def test_ci_reads_the_pyodide_release_from_runtime_json():
    workflow = (ROOT / ".github" / "workflows" / "run-tests.yml").read_text(encoding="utf-8")
    assert "jq -r .pyodide web/runtime.json" in workflow
    assert not re.search(r"pyodide@\d", workflow), "no release written out in the workflow"


# --------------------------------------------------------------------------- the weekly check of the pins
@pytest.fixture(scope="module")
def checker() -> ModuleType:
    """Load ``tools/check_web_runtime.py``, which is a script, not a module of the package."""
    spec = importlib.util.spec_from_file_location("check_web_runtime", ROOT / "tools" / "check_web_runtime.py")
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_runtime_pinned_to_the_latest_releases_is_not_behind(checker):
    pins = dict(requirement.split("==") for requirement in FROM_PYPI)
    assert checker.behind(RUNTIME, lambda: RUNTIME["pyodide"], pins.__getitem__) == []


def test_each_pin_that_is_not_the_latest_release_is_reported(checker):
    pins = dict(requirement.split("==") for requirement in FROM_PYPI)
    assert checker.behind(RUNTIME, lambda: "9.0.0", lambda _: "99.0") == [
        f"Pyodide: {RUNTIME['pyodide']} is pinned, and 9.0.0 is the latest release.",
        *(f"{name}: {pin} is pinned, and 99.0 is the latest release on PyPI." for name, pin in pins.items()),
    ]


def test_the_weekly_check_tries_the_published_app_and_the_pins():
    workflow = (ROOT / ".github" / "workflows" / "web-app-live.yml").read_text(encoding="utf-8")
    assert "python tools/check_web_runtime.py" in workflow
    # factori.al, where every reader arrives: the copy on GitHub Pages only sends them there (#1237).
    assert "APP: https://factori.al/\n" in workflow
    assert "github.io/process-improve/app" not in workflow
    assert '--web-app="$APP"' in workflow


def test_the_weekly_check_tries_the_newest_pyodide_on_the_wasm_and_live_tiers():
    """Changing ``pyodide`` in web/runtime.json is all a run on another release needs."""
    workflow = (ROOT / ".github" / "workflows" / "web-app-live.yml").read_text(encoding="utf-8")
    assert "https://registry.npmjs.org/pyodide/latest" in workflow
    assert """jq --arg v "$NEWEST" '.pyodide = $v' web/runtime.json""" in workflow
    assert "pytest tests/web/wasm tests/web/live --wasm --live" in workflow
