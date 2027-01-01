"""Assemble the no-install browser app into a directory that can be served.

Builds the wheel from this checkout, copies ``web/`` next to it and writes the
``wheels/manifest.json`` that ``web/worker.js`` reads, so the published page
always runs the code it was deployed from rather than the latest PyPI release.
The wheel and the page's own Python, ``bootstrap.py`` in an archive, go in a folder
named by their digest, so each deploy's Python has a URL of its own, which a browser
can keep for good and cannot confuse with an earlier deploy's; the manifest, fetched
past the cache, names both and the commit the app was built from. Both carry their
bytecode, compiled here for the Python that Pyodide runs, so the browser compiles
nothing at start-up, and the wheel leaves out the one folder of data the page never
reads.
It also runs the page's worked example through ``web/bootstrap.py``, the code the
page runs, and writes the results to ``demo.json``: the page draws them at first
paint while Python loads in the browser. Each of the book's examples in
``web/book-examples.json`` is made the same way into ``book/<name>.json``, which the page
opens from ``?book=<name>``, a link the book prints; so is each example of another published
source in ``web/published-examples.json``, opened from ``?example=<name>`` with its citation.
The docs workflow runs this into
``docs/_build/factorial``, which goes to https://factori.al/; GitHub Pages gets a copy with a
signpost to it in each page (``scripts/move_pages_copy.py``).

    uv run python scripts/build_web_app.py --serve

``--serve`` starts a plain HTTP server: Pyodide fetches its files, so opening
``index.html`` from disk (``file://``) does not work.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import functools
import hashlib
import html
import http.server
import importlib.util
import inspect
import itertools
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import urllib.request
import zipfile
from collections import Counter
from html.parser import HTMLParser
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, get_args

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent
WEB_SRC = ROOT / "web"
APP_FILES = (
    "index.html",
    "technical-details-how-factorial-works.html",
    "about.html",  # the old address of the page above, which forwards to it
    "features.html",
    "features.js",
    "FEATURES.md",
    "validation.html",
    "fr/index.html",  # a short introduction in another language, with the app's English words translated
    "it/index.html",
    "zh/index.html",
    "checked.json",
    "catalog/index.html",
    "catalog.js",
    "catalog-logic.js",
    "catalog-views.js",
    "catalog/reproduced/index.html",
    "reproduced.js",
    "reproduced-logic.js",
    "site.js",
    "usage.js",
    "usage.json",
    "field-chart.js",
    "app.js",
    "logic.js",
    "numbers.js",
    "limits.js",
    "corners.js",
    "picture.js",
    "charts.js",
    "python.js",
    "best.js",
    "report.js",
    "campaign.js",
    "study-file.js",
    "locker.js",
    "store.js",
    "glossary.js",
    "terms.js",
    "dialogs.js",
    "figure.js",
    "import.js",
    "worker-rpc.js",
    "offline.js",
    "sw.js",
    "sw-retire.js",
    "feedback.js",
    "vendor/modern-screenshot.mjs",
    # The app's typeface, Outfit (SIL Open Font License), from @fontsource-variable/outfit 5.2.5: served from here so
    # the page looks the same on every device and offline.
    "vendor/outfit/outfit-latin-wght-normal.woff2",
    "vendor/outfit/outfit-latin-ext-wght-normal.woff2",
    "vendor/outfit/LICENSE",
    # The concept map, at map/: its page, its module, the graph it draws (built in pid-book) and Cytoscape.
    "map/index.html",
    "map.js",
    "map/graph.json",
    "vendor/cytoscape.mjs",
    # KaTeX, for the formulas on a term's card: its script, its stylesheet and the fonts that names.
    "vendor/katex/katex.min.js",
    "vendor/katex/katex.min.css",
    "vendor/katex/fonts/KaTeX_AMS-Regular.woff2",
    "vendor/katex/fonts/KaTeX_Caligraphic-Bold.woff2",
    "vendor/katex/fonts/KaTeX_Caligraphic-Regular.woff2",
    "vendor/katex/fonts/KaTeX_Fraktur-Bold.woff2",
    "vendor/katex/fonts/KaTeX_Fraktur-Regular.woff2",
    "vendor/katex/fonts/KaTeX_Main-Bold.woff2",
    "vendor/katex/fonts/KaTeX_Main-BoldItalic.woff2",
    "vendor/katex/fonts/KaTeX_Main-Italic.woff2",
    "vendor/katex/fonts/KaTeX_Main-Regular.woff2",
    "vendor/katex/fonts/KaTeX_Math-BoldItalic.woff2",
    "vendor/katex/fonts/KaTeX_Math-Italic.woff2",
    "vendor/katex/fonts/KaTeX_SansSerif-Bold.woff2",
    "vendor/katex/fonts/KaTeX_SansSerif-Italic.woff2",
    "vendor/katex/fonts/KaTeX_SansSerif-Regular.woff2",
    "vendor/katex/fonts/KaTeX_Script-Regular.woff2",
    "vendor/katex/fonts/KaTeX_Size1-Regular.woff2",
    "vendor/katex/fonts/KaTeX_Size2-Regular.woff2",
    "vendor/katex/fonts/KaTeX_Size3-Regular.woff2",
    "vendor/katex/fonts/KaTeX_Size4-Regular.woff2",
    "vendor/katex/fonts/KaTeX_Typewriter-Regular.woff2",
    "map/og-card.png",
    "worker.js",
    "python-boot.js",
    "runtime.json",
    "start.txt",
    "bootstrap.py",
    "style.css",
    "favicon.svg",
    "apple-touch-icon.png",
    "icon-192.png",
    "icon-512.png",
    "og-card.png",
    # A picture of each chart, for the list of what Factorial does: tests/web/e2e/test_chart_pictures.py draws them.
    "chart-pictures/coefficients.webp",
    "chart-pictures/levels.webp",
    "chart-pictures/contour.webp",
    "chart-pictures/true_contour.webp",
    "chart-pictures/ternary.webp",
    "chart-pictures/true_ternary.webp",
    "chart-pictures/cox.webp",
    "chart-pictures/residuals.webp",
    "chart-pictures/half_normal.webp",
    "chart-pictures/perturbation.webp",
    "chart-pictures/main_effects.webp",
    "chart-pictures/interaction.webp",
    "chart-pictures/surface_3d.webp",
    "chart-pictures/cube.webp",
    "chart-pictures/normal_probability.webp",
    "chart-pictures/residuals_order.webp",
    "chart-pictures/prediction_variance.webp",
    "manifest.webmanifest",
    # The multivariate page, at mva/: it shares the wheel, wheels/manifest.json and runtime.json.
    "mva/index.html",
    "mva/mva.css",
    "mva/app.js",
    "mva/selection.js",
    "mva/views.js",
    "mva/link.js",
    "mva/table.js",
    "mva/worker.js",
    "mva/bootstrap.py",
    # Second opinion, at second-opinion/: it shares the wheel and runtime.json too. The build writes its examples
    # beside it, and the reviewer's instructions under review/ (write_review).
    "second-opinion/index.html",
    "second-opinion/review.css",
    "second-opinion/app.js",
    "second-opinion/counts.js",
    "second-opinion/own.js",
    "second-opinion/steps.js",
    "second-opinion/table.js",
    "second-opinion/worker.js",
    "second-opinion/bootstrap.py",
    "second-opinion/by-rule.txt",
    "review/index.html",  # Second opinion's address before 11 December 2026, which forwards to it
)


def build_wheel(dist: Path) -> Path:
    """Build the pure-Python wheel into ``dist`` and return its path."""
    shutil.rmtree(dist, ignore_errors=True)
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("uv not found on PATH; see https://docs.astral.sh/uv/")
    subprocess.run([uv, "build", "--wheel", "--out-dir", str(dist)], cwd=ROOT, check=True)  # noqa: S603
    wheels = sorted(dist.glob("process_improve-*.whl"))
    if not wheels:
        raise SystemExit(f"no wheel produced in {dist}")
    return wheels[-1]


#: The archive of the page's own Python, beside the wheel: ``bootstrap.py`` and, when it was compiled, its bytecode.
GLUE = "bootstrap.zip"

#: Where Pyodide keeps what it installs: the folder bytecode names its source in, should an error print it.
SITE_PACKAGES = "/lib/python{python}/site-packages"


def runtime() -> dict[str, Any]:
    """Return ``web/runtime.json``: the Pyodide release the page loads, and the Python that release runs."""
    return json.loads((WEB_SRC / "runtime.json").read_text(encoding="utf-8"))


def compile_bytecode(tree: Path, python: str) -> bool:
    """Compile every ``.py`` under ``tree`` for Python ``python``, beside its source; return whether it was done.

    Pyodide's own packages come compiled (the ``pyc`` distribution ``web/runtime.json`` names). This does the same
    for the app's Python, which the browser would otherwise compile at every start, for two to three seconds.
    Bytecode is read only by the minor version of Python that wrote it, so uv provides that interpreter; a
    browser that runs another one ignores the bytecode and compiles the source, as before. The bytecode is marked
    never to be checked against its source (PEP 552): an install changes the source's dates, and the two are made
    here together. It is compiled as Python runs it without ``-O``, as the browser does, whatever ``PYTHONOPTIMIZE``
    says where the build runs: bytecode of another level has another name, which the browser would not read.
    Without the interpreter (uv could not fetch it), the app is built without bytecode, and the manifest says so.
    """
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("uv not found on PATH; see https://docs.astral.sh/uv/")
    module = ["-m", "compileall", "-q", "-o", "0", "--invalidation-mode", "unchecked-hash"]
    paths = ["-s", str(tree), "-p", SITE_PACKAGES.format(python=python), str(tree)]
    done = subprocess.run(  # noqa: S603
        [uv, "run", "--no-project", "--python", python, "python", *module, *paths],
        capture_output=True,
        text=True,
        check=False,
        encoding="utf-8",
    )
    if done.returncode:
        said = (done.stderr or done.stdout).strip().splitlines()
        print(f"note: built without bytecode for Python {python}: {said[-1] if said else 'compileall failed'}")
    return done.returncode == 0


#: PyPI's record of one release of a package: its files, and what it requires.
PYPI_RELEASE = "https://pypi.org/pypi/{name}/{version}/json"


def _pypi_release(name: str, release: str) -> dict[str, Any]:
    """Return PyPI's record of one release: its files (``urls``) and what it requires (``info.requires_dist``)."""
    with urllib.request.urlopen(PYPI_RELEASE.format(name=name, version=release), timeout=30) as reply:  # noqa: S310
        return json.load(reply)


def on_demand_pins(plotly: str) -> dict[str, list[str]]:
    """Return what the page installs when a call first needs it, by the module the call lacks.

    The modules are ``onDemand``'s in ``web/worker.js``: the workbooks' packages at their pins in
    ``web/runtime.json``, and plotly at the release this build drew the worked example with.
    """
    return {"openpyxl": runtime()["micropip"], "plotly": [f"plotly=={plotly}"]}


def exact_files(pins: dict[str, list[str]], python: str) -> dict[str, dict[str, list[str]]] | None:
    """Resolve what the page installs on demand to exact files, so the page resolves nothing itself.

    For each module, ``wheels`` are the addresses of its pinned releases' pure-Python wheels on PyPI, and
    ``packages`` name what those require beyond each other, for Python ``python`` in a browser: packages of the
    Pyodide release, which the page loads from there. The page then installs them with no package index asked and
    no version chosen in the browser: every visit installs these files, and the copy kept for use without a
    network (``web/offline.js``) can name each one. PyPI is asked once per package, as the build runs. Where it
    cannot be asked, the build goes on without the exact files and says so: the page then installs each pin
    through the index, as a plain preview of ``web/`` does.
    """
    browser = {
        "extra": "",
        "python_version": python,
        "python_full_version": f"{python}.0",
        "sys_platform": "emscripten",
    }
    resolved = {}
    try:
        for module, requirements in pins.items():
            pinned = [requirement.split("==") for requirement in requirements]
            wheels, needed = [], set()
            for name, pin in pinned:
                record = _pypi_release(name, pin)
                wheels.append(next(f["url"] for f in record["urls"] if f["filename"].endswith("-none-any.whl")))
                required = [Requirement(line) for line in record["info"]["requires_dist"] or []]
                needed |= {canonicalize_name(r.name) for r in required if not r.marker or r.marker.evaluate(browser)}
            own = {canonicalize_name(name) for name, _ in pinned}
            resolved[module] = {"packages": sorted(needed - own), "wheels": wheels}
    except (OSError, ValueError, LookupError, StopIteration) as err:
        print(f"note: built without the exact files of the packages installed on demand: {type(err).__name__}: {err}")
        return None
    return resolved


def _pack(tree: Path, target: Path) -> None:
    """Zip the files under ``tree`` into ``target``, in one order and with one date, so the same files give one zip."""
    files = sorted((p for p in tree.rglob("*") if p.is_file()), key=lambda p: (".dist-info" in p.parts[-2], p))
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as packed:
        for path in files:  # a wheel lists its .dist-info folder last
            packed.writestr(zipfile.ZipInfo(path.relative_to(tree).as_posix()), path.read_bytes(), zipfile.ZIP_DEFLATED)


#: The folder of the wheel that the browser's copy leaves out: the reference catalog's sources, 29 MB that the build
#: turns into the catalog's pages (:func:`write_catalog`, :func:`write_reproduction`). Only
#: ``process_improve.experiments.reference_catalogue`` reads it, which the page's Python never imports
#: (``tests/web/api/test_browser_safe.py``), so the browser neither downloads it nor unpacks it at each start.
NOT_FOR_THE_PAGE = "process_improve/datasets/experiments/reference_catalogue"


def for_the_browser(wheel: Path, python: str) -> bool:
    """Make ``wheel`` the browser's copy: without what the page never reads, and with bytecode for Python ``python``.

    The wheel's RECORD lists what it then holds. Return whether the bytecode was made: without it the wheel is
    still the smaller copy, and its Python is compiled in the browser.
    """
    with tempfile.TemporaryDirectory() as scratch:
        tree = Path(scratch) / "wheel"
        with zipfile.ZipFile(wheel) as packed:
            packed.extractall(tree)
        shutil.rmtree(tree / NOT_FOR_THE_PAGE, ignore_errors=True)
        compiled = compile_bytecode(tree, python)
        (record,) = tree.glob("*.dist-info/RECORD")
        kept = [
            line
            for line in record.read_text(encoding="utf-8").splitlines()
            if not line.startswith(f"{NOT_FOR_THE_PAGE}/")
        ]
        for path in sorted(tree.rglob("*.pyc")):
            digest = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest()).rstrip(b"=").decode()
            kept.append(f"{path.relative_to(tree).as_posix()},sha256={digest},{path.stat().st_size}")
        record.write_text("".join(f"{line}\n" for line in kept), encoding="utf-8", newline="")
        _pack(tree, wheel)
    return compiled


def glue_archive(target: Path, python: str) -> bool:
    """Pack ``web/bootstrap.py`` into ``target`` with its bytecode for Python ``python``; say whether it has any."""
    with tempfile.TemporaryDirectory() as scratch:
        tree = Path(scratch)
        shutil.copy2(WEB_SRC / "bootstrap.py", tree / "bootstrap.py")
        compiled = compile_bytecode(tree, python)
        _pack(tree, target)
    return compiled


def commit() -> str | None:
    """Name the commit the app is built from: the one CI checked out, else this checkout's, if git can tell."""
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    git = shutil.which("git")
    if git is None:
        return None
    head = subprocess.run(  # noqa: S603
        [git, "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False, encoding="utf-8"
    )
    return head.stdout.strip() or None


def committed(sha: str | None) -> str | None:
    """Give the day the commit ``sha`` was made, as ``2026-11-13``, if git can tell.

    The page dates its version by it.
    """
    git = shutil.which("git")
    if sha is None or git is None:
        return None
    shown = subprocess.run(  # noqa: S603
        [git, "show", "-s", "--format=%cs", sha],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        encoding="utf-8",
    )
    day = shown.stdout.strip()
    return day if re.fullmatch(r"\d{4}-\d{2}-\d{2}", day) else None


def committed_at(sha: str | None) -> str | None:
    """Give the moment the commit ``sha`` was made, as ``2026-11-13T16:42:07+01:00``, if git can tell.

    The page shows it in the reader's own time zone, to the minute, so two builds of one day are told apart.
    """
    git = shutil.which("git")
    if sha is None or git is None:
        return None
    shown = subprocess.run(  # noqa: S603
        [git, "show", "-s", "--format=%cI", sha],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        encoding="utf-8",
    )
    moment = shown.stdout.strip()
    return moment if re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(Z|[+-]\d{2}:\d{2})", moment) else None


@functools.cache
def load_bootstrap(file: str = "bootstrap.py") -> ModuleType:
    """Load a page's Python from its file under ``web/``, as the page's worker loads it into Pyodide."""
    spec = importlib.util.spec_from_file_location(f"web_{Path(file).parent.name}_bootstrap", WEB_SRC / file)
    if spec is None or spec.loader is None:
        raise SystemExit(f"web/{file} could not be loaded")
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    return bootstrap


def caller(what: str) -> Callable[[str, dict], Any]:
    """Return a way to call an entry point of ``web/bootstrap.py`` as the page does; a refusal stops the build."""
    bootstrap = load_bootstrap()

    def call(fn: str, payload: dict) -> Any:  # noqa: ANN401
        reply = json.loads(getattr(bootstrap, fn)(json.dumps(payload)))
        if not reply["ok"]:
            raise SystemExit(f"{fn} failed on {what}: {reply['error']}")
        return reply["result"]

    return call


def worked_example() -> dict[str, Any]:
    """Run the page's worked example through ``web/bootstrap.py``, as the page runs it live.

    Every key the page reads at first paint is a reply of the same entry point the page
    calls, so the example drawn before Python loads and the one computed in the browser
    are the same code's output.
    """
    call = caller("the worked example")
    inputs = load_bootstrap().DEMO
    design = call("api_make_design", inputs["design"])
    held = {"spec": design["spec"], "columns": design["columns"], "rows": design["rows"]}
    simulation = call(
        "api_simulate", {**held, "scenario": inputs["scenario"], "sigma": inputs["sigma"], "seed": inputs["seed"]}
    )
    request = {**held, "responses": simulation["responses"], "model": inputs["model"], "truth": simulation["truth"]}

    # The designs that can learn what the example aims to, as Plan lists them: every design the page offers for
    # the same factors, made and compared on the nine measures, with power for the smallest change its response names.
    comparison = call(
        "api_candidates",
        {
            "factors": inputs["design"]["factors"],
            "model": inputs["design"]["aim"],
            "response": inputs["design"]["response"],
            "response_info": inputs["design"]["response_info"],
        },
    )
    analysis = call("api_analyze_runs", request)
    best = call("api_best_settings", request)  # the page finds the best settings for the goal once the model is fitted
    following = call("api_next_runs", request)  # and then what the results call for next
    models = {design["spec"]["response"]: inputs["model"]}  # the what-if panel's fit of each response
    return {
        "version": version("process-improve"),
        "inputs": inputs,
        "design": design,
        "simulation": simulation,
        "analysis": analysis,
        "best": best,
        "next": following,
        "predictors": call("api_predictors", {**request, "models": models}),
        "plots": call("api_plots", {**request, **({"best": best["coded"]} if best.get("coded") else {})}),
        "comparison": comparison,
    }


#: The book's examples that the page opens by name: ``?book=<name>`` opens ``book/<name>.json``, built from each.
#: The reviewer's worked examples, which the review page shows: each folder holds a made-up report, the review of it
#: and the record of the review's tool calls.
REVIEW_EXAMPLES = ROOT / "skills" / "doe-reviewer" / "examples"


def review_examples() -> dict[str, Any]:
    """Return what the review page shows: each tool's short line, and each worked example as it was stored.

    An example is a made-up report, the review of it, the record of the review's calls, the link that opens its
    runs in Factorial, and the review drawn as a page with the Python code that reproduces it. The page is drawn
    here by ``web/second-opinion/bootstrap.py``, which also draws a review made in the browser: so a stored review
    opens at once, no language model reads its report again, and Python does not start. The examples come in the
    order of what they review: a plan, a set of results, a finished analysis.
    """
    from process_improve.review import link as review_link  # noqa: PLC0415 - the docs environment has it
    from process_improve.review.schema import State  # noqa: PLC0415

    glue = load_bootstrap("second-opinion/bootstrap.py")

    def ask(fn: str, request: dict[str, Any]) -> dict[str, Any]:
        reply = json.loads(getattr(glue, fn)(json.dumps(request)))
        if not reply.pop("ok"):
            raise SystemExit(f"{fn} failed on the review page's examples: {reply['error']}")
        return reply

    examples = []
    for folder in sorted(path.parent for path in REVIEW_EXAMPLES.glob("*/review.json")):
        review = json.loads((folder / "review.json").read_text(encoding="utf-8"))
        lines = (folder / "trace.jsonl").read_text(encoding="utf-8").splitlines()
        calls = glue._clean([json.loads(line) for line in lines if line.strip()])  # as the page holds a call it made
        link, said = review_link.link(review, calls, ROOT)
        if link is None:
            raise SystemExit(f"The review page's example {folder.name} has no link: {said}")
        document = (folder / "report.md").read_text(encoding="utf-8")
        asked = {"review": review, "calls": calls, "document": document, "link": link, "said": said}
        examples.append({"name": folder.name, **asked, "stored": ask("api_report", asked)})
    order = get_args(State)
    examples.sort(key=lambda example: order.index(example["review"]["reading"]["state"]))
    return {"tools": ask("api_tools", {})["tools"], "code": tool_code(), "examples": examples}


def tool_code() -> dict[str, Any]:
    """Say where each tool's code is: the commit this build is of, and each tool's file and first line.

    The review page links a tool's name to it, so a reader opens the code that ran, and not what the branch holds
    later. A tool whose code is outside this checkout (the package installed from a wheel) gets no link.
    """
    from process_improve import tool_spec  # noqa: PLC0415 - the docs environment has it

    tool_spec.get_tool_specs()  # the tools register themselves when they are first asked for
    found = {}
    for name, tool in sorted(tool_spec._TOOL_REGISTRY.items()):  # the registry holds the functions themselves
        function = inspect.unwrap(tool)
        path = Path(inspect.getsourcefile(function) or "").resolve()
        if path.is_relative_to(ROOT):
            found[name] = f"{path.relative_to(ROOT).as_posix()}#L{inspect.getsourcelines(function)[1]}"
    return {"commit": commit(), "tools": found}


def write_review(out_dir: Path) -> None:
    """Write ``second-opinion/examples.json``, which the review page opens, and ``review/reviewer.json``.

    The second is what the server gives the language model that reviews a reader's own report
    (``deploy/factorial/review_relay.py``): the instructions, each tool's line and a review's fixed words. It is
    written at the build, from the package the page runs, so the model is told of the tools the browser has. It
    stays under review/, where the page was before 11 December 2026: the relay reads it there, and a relay that
    looked for it elsewhere would refuse every review from the deploy until the server's relay was installed again.
    """
    from process_improve.review import brief  # noqa: PLC0415 - the docs environment has it

    for name, holds in {"second-opinion/examples.json": review_examples(), "review/reviewer.json": brief()}.items():
        path = out_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(holds, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")


BOOK_EXAMPLES = WEB_SRC / "book-examples.json"
#: Examples from published sources other than the book, each with its citation: ``?example=<name>``
#: opens one from the same ``book/`` folder and index as the book's.
PUBLISHED_EXAMPLES = WEB_SRC / "published-examples.json"
#: Where the book is published; each example names its page under here.
BOOK = "https://learnche.org/pid/"
#: The name ``?example=`` gives the worked example (``WORKED`` in ``web/campaign.js``), which no other may take.
WORKED = "worked"
#: The latest campaign format the page reads (``CAMPAIGN_VERSION`` in ``web/campaign.js``).
CAMPAIGN_VERSION = 19
#: The format of a study of one factor (``ONE_FACTOR_FORMAT`` in ``web/campaign.js``): a page from before it could
#: not analyze one, and refuses it in a sentence. A study of more factors keeps format 1.
ONE_FACTOR_FORMAT = 2
#: The format of a study with a categorical factor that lists its levels (``LEVELS_FORMAT`` in ``web/campaign.js``):
#: three or more, or two that read as numbers, which a page of an earlier format would misread.
LEVELS_FORMAT = 3
#: The format of a study of more than :data:`FEW_FACTORS` factors (``MANY_FACTORS_FORMAT`` in ``web/campaign.js``),
#: whose factor list a page of an earlier format refuses as too long.
MANY_FACTORS_FORMAT = 4
#: The format of a study with settings kept from the what-if panel (``WHAT_IF_FORMAT`` in ``web/campaign.js``), which
#: a page of an earlier format would drop on its next save. The build keeps none, so no example takes it.
WHAT_IF_FORMAT = 5
#: The format of a study that reads a curve on each run (``CURVE_FORMAT`` in ``web/campaign.js``), which a page of
#: an earlier format would drop on its next save. No example the build makes reads one.
CURVE_FORMAT = 6
#: The format of a study with runs set aside from a fit (``SET_ASIDE_FORMAT`` in ``web/campaign.js``), which a page
#: of an earlier format would drop on its next save. No example the build makes sets one aside.
SET_ASIDE_FORMAT = 7
#: The format of a study that keeps a target or a window typed in Learn (``TARGETS_FORMAT`` in ``web/campaign.js``),
#: which a page of an earlier format would drop on its next save. No example the build makes keeps one.
TARGETS_FORMAT = 8
#: The format of a study that builds on an earlier one (``ROUNDS_FORMAT`` in ``web/campaign.js``), which a page of
#: an earlier format would cut loose on its next save. No example the build makes builds on another.
ROUNDS_FORMAT = 9
#: The format of a study with a run made at settings that differ from the plan (``PLANNED_FORMAT`` in
#: ``web/campaign.js``). No example the build makes has one.
PLANNED_FORMAT = 10
#: The format of a study whose design sets a factor once for a group of runs (``WHOLE_PLOT_FORMAT`` in
#: ``web/campaign.js``): a split-plot study of the catalog, opened with its whole plots.
WHOLE_PLOT_FORMAT = 11
#: The format of a study with settings of its own, such as its color map (``SETTINGS_FORMAT`` in
#: ``web/campaign.js``). No example the build makes has any.
SETTINGS_FORMAT = 12
#: The format of a study judged at a significance level of its own (``SIGNIFICANCE_FORMAT`` in
#: ``web/campaign.js``). No example the build makes has one.
SIGNIFICANCE_FORMAT = 13
#: The format of a study that keeps what its trade-off chart shows (``TRADE_FORMAT`` in ``web/campaign.js``).
#: No example the build makes has one.
TRADE_FORMAT = 14
#: The format of a study whose factors have a possible range (``POSSIBLE_FORMAT`` in ``web/campaign.js``).
#: No example the build makes has one.
POSSIBLE_FORMAT = 15
#: The format of a study that says how each run is made (``PROCEDURE_FORMAT`` in ``web/campaign.js``).
#: No example the build makes has one.
PROCEDURE_FORMAT = 16
#: The format of a study with a goal whose desirability is the smooth curve (``SMOOTH_FORMAT`` in ``web/campaign.js``).
#: No example the build makes has one.
SMOOTH_FORMAT = 17
#: The format of a study whose runs come in two kinds of plot (``TWO_PLOTS_FORMAT`` in ``web/campaign.js``).
#: No example the build makes has one.
TWO_PLOTS_FORMAT = 18
#: The format of a study with a response that is pass and fail, or a count (``KINDS_FORMAT`` in ``web/campaign.js``).
KINDS_FORMAT = 19
#: The most factors a study of format 3 or earlier holds (``FEW_FACTORS`` in ``web/campaign.js``).
FEW_FACTORS = 12


def study_format(spec: dict[str, Any]) -> int:
    """Return the lowest campaign format that holds a study of this specification (``studyFormat`` in campaign.js)."""
    if any((info or {}).get("kind") for info in [spec.get("response_info"), *(spec.get("responses") or [])]):
        return KINDS_FORMAT
    if (spec.get("options") or {}).get("very_hard_to_change"):
        return TWO_PLOTS_FORMAT
    if (spec.get("options") or {}).get("hard_to_change"):
        return WHOLE_PLOT_FORMAT
    if len(spec["factors"]) > FEW_FACTORS:
        return MANY_FACTORS_FORMAT
    if any("levels" in f for f in spec["factors"]):
        return LEVELS_FORMAT
    return ONE_FACTOR_FORMAT if len(spec["factors"]) == 1 else 1


#: How near, in coded units, a run of the book must come to a run of the design: the book prints
#: a rotatable design's axial distance, the square root of 2, as 1.41.
CODED_TOLERANCE = 0.01


def book_examples() -> list[dict[str, Any]]:
    """Return the book's examples as ``web/book-examples.json`` lists them."""
    return json.loads(BOOK_EXAMPLES.read_text(encoding="utf-8"))["examples"]


def published_examples() -> list[dict[str, Any]]:
    """Return the examples of published sources that the page opens, as ``web/published-examples.json`` lists them."""
    return json.loads(PUBLISHED_EXAMPLES.read_text(encoding="utf-8"))["examples"]


def coded(setting: float | str, factor: dict[str, Any]) -> float:
    """Return a run's setting of a factor in coded units: the low level -1 and the high level +1.

    A categorical factor's levels are spread evenly from -1 at its first to +1 at its last, as the page codes them.
    """
    bootstrap = load_bootstrap()
    if bootstrap._categorical(factor):
        levels = bootstrap._levels_of(factor)
        return -1.0 + 2.0 * bootstrap._level_index(setting, levels) / (len(levels) - 1)
    centre, half_range = (factor["high"] + factor["low"]) / 2, (factor["high"] - factor["low"]) / 2
    return (float(setting) - centre) / half_range


def in_book_order(design: dict[str, Any], entry: dict[str, Any], days: dict[int, int]) -> list[list] | str:
    """Return the design's runs in the order of the book's table, or say which of the book's runs it lacks.

    Each of the book's runs is found among the design's by its coded settings, and by its block
    where the book gives one: ``days`` maps the book's day to the design's block. The row's
    standard order becomes its place in the book's table, its run order the one the book
    prints (else that place), and its block the book's day.
    """
    columns, factors = design["columns"], design["spec"]["factors"]
    at = {name: i for i, name in enumerate(columns)}
    n = len(entry["runs"])
    order, blocks = entry.get("order", range(1, n + 1)), entry.get("blocks", [None] * n)
    unused, rows = list(design["rows"]), []
    for number, (run, ran, day) in enumerate(zip(entry["runs"], order, blocks, strict=True), start=1):

        def matches(row: list, settings: list = run[:-1], day: int | None = day) -> bool:
            near = all(
                abs(coded(row[at[f["name"]]], f) - s) <= CODED_TOLERANCE for f, s in zip(factors, settings, strict=True)
            )
            return near and (day is None or row[at["Block"]] == days[day])

        found = next((i for i, row in enumerate(unused) if matches(row)), None)
        if found is None:
            return f"its run {number}, {run[:-1]}, is not a run of the design"
        row = list(unused.pop(found))
        row[at["Std order"]], row[at["Run order"]] = number, ran
        if day is not None:
            row[at["Block"]] = day
        rows.append(row)
    if unused:
        return f"the design has {len(unused)} runs more than the book lists"
    return rows


def book_example(entry: dict[str, Any]) -> dict[str, Any]:
    """Make one of the book's examples into what the page opens from ``?book=<name>``: its campaign and its page."""
    return {
        "name": entry["name"],
        "title": entry["title"],
        "book": BOOK + entry["page"],
        "note": entry.get("note", ""),
        "campaign": campaign_of(entry, f"the book's example {entry['name']!r}"),
    }


def published_example(entry: dict[str, Any]) -> dict[str, Any]:
    """Make an example of a published source into what the page opens from ``?example=<name>``.

    In place of the book's page it carries its source, as the reference catalog cites it: the
    citation, where in the source its runs are printed, and the address the source is read at.
    """
    from process_improve.experiments.reference_catalogue import (  # noqa: PLC0415 - the docs environment has it
        reference_sources,
    )

    source = reference_sources()[entry["source"]]
    return {
        "name": entry["name"],
        "title": entry["title"],
        "source": {"cite": source["cite"], "where": entry["where"], "url": source["url"]},
        "note": entry.get("note", ""),
        "campaign": campaign_of(entry, f"the published example {entry['name']!r}"),
    }


def campaign_of(entry: dict[str, Any], what: str) -> dict[str, Any]:
    """Return the campaign an example opens: its design, and its runs and results in the source's order.

    The design is made as Plan makes it, and its runs put in the order of the source's table,
    each with the source's result, so the page's run sheet reads as the source's table does. The
    design may number its blocks otherwise than the source numbers its days: each way of
    pairing them is tried.
    """
    design = caller(what)("api_make_design", entry["design"])
    labels = sorted(set(entry.get("blocks", [])))
    attempts = [
        in_book_order(design, entry, dict(zip(labels, paired, strict=True)))
        for paired in itertools.permutations(labels)
    ]
    rows = next((rows for rows in attempts if isinstance(rows, list)), None)
    if rows is None:
        raise SystemExit(f"{what}: {attempts[0]}")
    return {
        "v": study_format(design["spec"]),
        "title": entry["title"],
        "design": {
            "spec": design["spec"],
            "columns": design["columns"],
            "rows": rows,
            "model": design["model"],
            "n_runs": len(rows),
            "facts": design["facts"],
            "outside_range": design["outside_range"],
        },
        "responses": [run[-1] for run in entry["runs"]],
        "sources": ["entered"] * len(rows),
        "model": entry.get("model", ""),
    }


def write_book(out_dir: Path) -> None:
    """Write ``book/<name>.json`` for each example, the book's and the published ones, and ``book/index.json``."""
    examples = [book_example(entry) for entry in book_examples()]
    examples += [published_example(entry) for entry in published_examples()]
    names = [example["name"] for example in examples]
    if len(set(names)) != len(names):
        raise SystemExit(f"Two examples share a name: {sorted({n for n in names if names.count(n) > 1})}")
    if WORKED in names:
        raise SystemExit(f"An example is named {WORKED!r}, which ?example= keeps for the worked example.")
    (out_dir / "book").mkdir()
    for example in examples:
        (out_dir / "book" / f"{example['name']}.json").write_text(
            json.dumps(example, separators=(",", ":")) + "\n", encoding="utf-8"
        )
    (out_dir / "book" / "index.json").write_text(json.dumps(book_index(examples), indent=1) + "\n", encoding="utf-8")


def book_index(examples: list[dict[str, Any]]) -> dict[str, Any]:
    """Return ``book/index.json``: each example's name, title, and its page of the book or its source."""
    keys = ("name", "title", "book", "source")
    return {"examples": [{key: example[key] for key in keys if key in example} for example in examples]}


# --------------------------------------------------------------------------- the design catalog
#: The format of ``catalog/index.json`` and its detail files, which ``web/catalog.js`` reads.
CATALOG_VERSION = 1
#: What the catalog page reads of every design at once beyond the library's facets: whether the page's
#: design has the source's runs, whether the page opens the design, the detail file that holds it, and
#: whether its detail holds the measures the page compares designs on.
CATALOG_FIELDS = ("regenerable", "open", "detail", "compared")
#: The longest title and units a campaign may carry (``checkCampaign`` in ``web/campaign.js``).
TITLE_MOST, UNITS_MOST = 200, 32


def _coded_runs(design: dict[str, Any]) -> Counter:
    """Count a design's runs by their coded settings, rounded, as the page made them."""
    columns, factors = design["columns"], design["spec"]["factors"]
    at = {name: i for i, name in enumerate(columns)}
    return Counter(tuple(round(coded(row[at[f["name"]]], f), 2) for f in factors) for row in design["rows"])


def _campaign(title: str, design: dict[str, Any], responses: list[float | None]) -> dict[str, Any]:
    """Return what a link opens: a design the page made, and a result, or a blank, for each run."""
    return {
        "v": study_format(design["spec"]),
        "title": title[:TITLE_MOST],
        "design": {
            key: design[key] for key in ("spec", "columns", "rows", "model", "n_runs", "facts", "outside_range")
        },
        "responses": responses,
        "sources": ["entered" if v is not None else None for v in responses],
        "model": "",
    }


def generated_campaign(record: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """Return the campaign that opens a generated design, made by the page in its own randomized run order.

    The page's design must have the record's runs: the catalog draws one design and opens the same one.
    """
    spec = record["spec"]
    designs = load_bootstrap().DESIGNS
    if spec["design_type"] not in designs:
        return None, "the page does not make this kind of design"
    options = dict(spec["options"])
    if "budget" in designs[spec["design_type"]]["options"] and "budget" not in options:
        # The page makes such a design in the number of runs its reader chooses, and opens on its own number:
        # the library's design of no stated size is another design, so its runs are opened as they are.
        return None, "the page makes this design in a number of runs you choose"
    if "array" in spec:  # an orthogonal array, all its columns: the page makes it when it takes every column
        info = designs[spec["design_type"]]
        if not info["min_factors"] <= len(record["factors"]) <= info["max_factors"]:
            return None, f"the page makes this design for {info['min_factors']} to {info['max_factors']} factors"
        levels = taguchi_options(record)
        if isinstance(levels, str):
            return None, levels
        options |= levels
    factors = [page_factor({**f, "units": ""}) for f in record["factors"]]
    asked = {"design_type": spec["design_type"], "factors": factors, "response": "y", **options}
    design = caller(f"the catalog's design {record['id']!r}")("api_make_design", asked)
    drawn = Counter(tuple(round(v, 2) for v in row) for row in record["coded_runs"])
    if _coded_runs(design) != drawn:
        raise SystemExit(f"the catalog's design {record['id']!r}: the page makes other runs than the library drew")
    return _campaign(record["title"], design, [None] * design["n_runs"]), ""


def taguchi_options(record: dict[str, Any]) -> dict[str, Any] | str:
    """Return the page's options for a Taguchi array with a record's runs, or say why the page cannot make it.

    The page runs every numeric factor of an array at two levels, or every one at three (``n_levels``), and
    each categorical factor at its own: so the numeric factors' runs must all take two levels, or all three.
    """
    runs = record["coded_runs"]
    numeric = [j for j, f in enumerate(record["factors"]) if f.get("type") == "numeric"]
    counts = {len({round(row[j], 6) for row in runs}) for j in numeric}
    if counts <= {2}:
        return {}
    if counts == {3}:
        return {"n_levels": 3}
    return "the page runs every numeric factor of a Taguchi array at 2 levels, or every one at 3"


def _page_levels(factor: dict[str, Any]) -> list[str] | None:
    """Return a categorical factor's levels as the page labels them, in the source's order; None if it refuses them.

    The source lists them, or gives the two as its low and high, which then go low first, as the catalog codes
    them. A label may read as a number, such as lot 1 or 2: the factor is categorical because the source says so.
    """
    from process_improve.experiments.design_catalog import _levels  # noqa: PLC0415 - the docs environment has it

    try:
        return list(load_bootstrap()._categorical_factor(str(factor["name"]), _levels(factor)).levels or [])
    except ValueError:
        return None


def page_factor(factor: dict[str, Any]) -> dict[str, Any]:
    """Write a source's factor as the page asks for it: a numeric factor's range and units, a categorical's levels.

    A source may write a range high first, coding its larger setting -1; the page's range goes low to high, so it
    codes that factor the other way round (see :func:`page_coded_runs`), and the runs, in the factor's own units,
    are the source's.
    """
    if factor.get("type") == "categorical":
        return {"name": factor["name"], "type": "categorical", "levels": _page_levels(factor), "units": ""}
    units = str(factor.get("units") or "")[:UNITS_MOST]
    low, high = sorted((factor["low"], factor["high"]))
    return {"name": factor["name"], "low": low, "high": high, "units": units}


def page_coded_runs(record: dict[str, Any]) -> list[list[float]]:
    """Return a record's coded runs as the page codes them, every numeric factor's range low to high.

    A source that writes a range high first codes the factor's larger setting -1, and :func:`page_factor` gives
    the page that range low to high, so the same setting is +1 on the page: its column is turned over. Each run
    keeps its settings in the factor's own units.
    """
    turned = [
        -1.0 if f.get("type") == "numeric" and _page_factor(f) and f["low"] > f["high"] else 1.0
        for f in record["factors"]
    ]
    return [[v * sign for v, sign in zip(row, turned, strict=True)] for row in record["coded_runs"]]


def _too_many_levels(factor: dict[str, Any]) -> bool:
    """Say whether a categorical factor has more levels than the page takes."""
    return factor.get("type") == "categorical" and len(factor.get("levels") or []) > load_bootstrap().MAX_LEVELS


def _page_factor(factor: dict[str, Any]) -> bool:
    """Say whether the page takes a factor as the source gives it: a name, and a numeric range or categorical levels."""
    if not str(factor["name"]).isidentifier():
        return False
    if factor.get("type") == "categorical":
        return _page_levels(factor) is not None
    low, high = factor.get("low"), factor.get("high")
    numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (low, high))
    return factor.get("type") == "numeric" and numbers and low != high


def _factors_refused(factors: list[dict[str, Any]]) -> str:
    """Say why the page refuses a design's factors, or return "": too many levels, or a name, type or range."""
    if any(map(_too_many_levels, factors)):
        return f"a categorical factor has more than the {load_bootstrap().MAX_LEVELS} levels the page takes"
    if not all(map(_page_factor, factors)):
        return "a factor's name, type or range is not one the page accepts"
    return ""


def _blank_label(factor: dict[str, Any]) -> bool:
    """Say whether a factor has a label a spreadsheet reads back as a blank cell, such as None: the page refuses it."""
    bootstrap = load_bootstrap()
    raw = factor.get("levels") or [factor.get("low"), factor.get("high")]
    return any(bootstrap._label(v) in bootstrap.BLANK_LABELS for v in raw)


def _example_of(record: dict[str, Any]) -> dict[str, Any] | str:
    """Write a published record as the book's examples are written, for :func:`campaign_of`; or say why it cannot be.

    The design's specification is what the page would make for it: its type, its factors, a center run for
    each one the source prints and, where the source repeats every other run, that many replicates. A
    central composite design's axial distance is read off the runs, and so are a Taguchi array's levels.
    """
    designs = load_bootstrap().DESIGNS
    design_type, factors, runs = record["design_type"], record["factors"], record["coded_runs"]
    info = designs[design_type]
    if record["split_plot"] or record["blocked"]:
        made = "whole plots" if record["split_plot"] else "blocks"
        return f"the page makes its designs in {made} of its own"
    if not runs or any(v is None for row in runs for v in row):
        return "the source prints no complete table of runs"
    if not info["min_factors"] <= len(factors) <= info["max_factors"]:
        return f"the page makes this design for {info['min_factors']} to {info['max_factors']} factors"
    if why := _factors_refused(factors):
        return why
    runs = page_coded_runs(record)  # in the page's coding, so each result is at the source's settings
    names = [f["name"] for f in factors]
    response = next(
        (r["name"] for r in record["responses"] if r["name"].isidentifier() and r["name"] not in names), "y"
    )
    options: dict[str, Any] = {}
    if "n_center_points" in info["options"]:
        options["n_center_points"] = record["n_centre"] or 0
    repeats = Counter(tuple(row) for row in runs if any(v != 0 for v in row))
    if len(set(repeats.values())) == 1 and (times := next(iter(repeats.values()))) > 1:
        options["n_replicates"] = times
    if design_type == "ccd":
        axial = max(abs(v) for row in runs for v in row)
        options["alpha"] = "face_centered" if abs(axial - 1) < CODED_TOLERANCE else round(axial, 4)
    if design_type == "taguchi":
        levels = taguchi_options(record)
        if isinstance(levels, str):
            return levels
        options |= levels
    values = record["response_values"].get(response) or [None] * len(runs)
    return {
        "name": record["id"],
        "title": record["title"][:TITLE_MOST],
        "design": {
            "design_type": design_type,
            "factors": [page_factor(f) for f in factors],
            "response": response,
            **options,
        },
        "runs": [[*row, value] for row, value in zip(runs, values, strict=True)],
    }


def published_campaign(record: dict[str, Any]) -> tuple[dict[str, Any] | None, str, bool]:
    """Return the campaign that opens a published design, the reason there is none, and whether the page tried.

    The page makes the design from what the source prints, and it opens only when the page's design has
    exactly the source's runs, in the source's order and with its results: so a campaign also says that
    the library regenerates the published design, to within the source's rounding. A fraction is tried at
    each resolution the page makes.
    """
    if record["design_type"] not in load_bootstrap().DESIGNS:
        return None, "the page does not make this kind of design", False
    example = _example_of(record)
    if isinstance(example, str):
        return None, example, False
    k = len(record["factors"])
    resolutions = list(range(3, min(5, k) + 1)) if record["design_type"] == "fractional_factorial" else [None]
    reasons = []
    for resolution in resolutions:
        asked = (
            example if resolution is None else {**example, "design": {**example["design"], "resolution": resolution}}
        )
        try:
            campaign = campaign_of(asked, f"the catalog's design {record['id']!r}")
        except SystemExit as stop:
            reasons.append(str(stop).split(": ", 1)[-1])
            continue
        campaign["sources"] = ["entered" if v is not None else None for v in campaign["responses"]]
        return campaign, "", True
    return None, f"the page's design differs from the source's: {reasons[0]}", True


def _response_of(record: dict[str, Any]) -> str:
    """Name the response a design opens with: the source's first one that can name a column, else ``y``."""
    names = [f["name"] for f in record["factors"]]
    return next((r["name"] for r in record["responses"] if r["name"].isidentifier() and r["name"] not in names), "y")


def _given_setting(value: float, factor: dict[str, Any]) -> float | str | None:
    """Return a coded setting in the factor's own units, or its label; None for a setting between two labels.

    A categorical factor's levels lie evenly from -1 at its first to +1 at its last, as the source codes them, to
    the six decimals the catalog keeps.
    """
    if factor.get("type") == "categorical":
        levels = _page_levels(factor) or []
        place = (value + 1) / 2 * (len(levels) - 1)
        on = abs(place - round(place)) < CODED_TOLERANCE and 0 <= round(place) < len(levels)
        return levels[round(place)] if on else None
    middle, half = (factor["low"] + factor["high"]) / 2, (factor["high"] - factor["low"]) / 2
    return float(f"{middle + value * half:.10g}")


def _block_numbers(blocks: list[Any]) -> list[int]:
    """Give each run's block a number 1, 2, ... as the page takes them: by the source's numbers, else as printed.

    A source numbers its blocks, or names them (days, lots, operators): named blocks keep the order in which
    the run table first prints them.
    """
    from process_improve.experiments.design_catalog import _level_label  # noqa: PLC0415 - the docs environment has it

    labels = [_level_label(b) for b in blocks]
    order = list(dict.fromkeys(labels))
    numbers = {label: load_bootstrap()._number(label) for label in order}
    if all(n is not None for n in numbers.values()):
        order.sort(key=lambda label: numbers[label])
    place = {label: i for i, label in enumerate(order, 1)}
    return [place[label] for label in labels]


def _not_given(record: dict[str, Any]) -> str:
    """Say why the page cannot take a design's runs as given, or return "" when it can: the first reason that holds."""
    bootstrap = load_bootstrap()
    info, most = bootstrap.GIVEN_INFO, bootstrap.MAX_GIVEN_RUNS
    runs, factors, blocks = record["coded_runs"], record["factors"], record.get("blocks") or []
    plots = record.get("whole_plots") or []
    low, high = info["min_factors"], info["max_factors"]
    complete = bool(runs) and all(v is not None for row in runs for v in row)
    reasons = (
        (lambda: record["kind"] == "facts", "the source prints facts about designs here, not the runs of one"),
        (lambda: record["kind"] == "sample", "nothing is varied: the runs measure one sample, with no factor to set"),
        (
            lambda: record["blocked"] and (not blocks or None in blocks),
            "the source runs the design in blocks, but does not print each run's block",
        ),
        (
            lambda: len(set(_block_numbers(blocks))) > bootstrap.MAX_GIVEN_BLOCKS,
            f"the page takes runs in at most {bootstrap.MAX_GIVEN_BLOCKS} blocks",
        ),
        (
            lambda: len(blocks) > 1 and len(set(_block_numbers(blocks))) == len(blocks),
            "each run is in a block of its own, so the blocks leave nothing to compare",
        ),
        (lambda: not complete, "the source prints no complete table of runs"),
        (
            lambda: record["split_plot"] and (not plots or None in plots),
            "the source runs the design in whole plots, but does not say which runs share one",
        ),
        (lambda: record["n_mixture"], "the page makes mixtures of its own, but takes no mixture's runs as given"),
        (lambda: not low <= len(factors) <= high, f"the page opens designs of {low} to {high} factors"),
        (lambda: len(runs) > most, f"the page holds at most {most} runs"),
        (lambda: any(map(_blank_label, factors)), "a spreadsheet reads a label such as None as a blank cell"),
    )
    return next((why for holds, why in reasons if holds()), "") or _factors_refused(factors)


def given_campaign(record: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """Return the campaign that opens a design as its runs are given, and the reason there is none.

    It opens a design the page does not make, or makes differently, with the runs as the source prints
    them, or as the library made them: in their order, in the factors' own units, with the source's
    results, and in the source's blocks and whole plots. The page takes runs of 1 to ``MAX_FACTORS`` numeric
    or categorical factors (40, in ``web/bootstrap.py``).
    """
    if why := _not_given(record):
        return None, why
    runs, factors = record["coded_runs"], record["factors"]
    rows = [[_given_setting(v, f) for v, f in zip(row, factors, strict=True)] for row in runs]
    if any(v is None for row in rows for v in row):
        return None, "a run sets a categorical factor between two of its levels"
    response = _response_of(record)
    asked = {
        "design_type": "given",
        "factors": [page_factor(f) for f in factors],
        "response": response,
        "runs": rows,
        **({"blocks": _block_numbers(record["blocks"])} if record.get("blocks") else {}),
        **({"whole_plots": _block_numbers(record["whole_plots"])} if record.get("whole_plots") else {}),
    }
    design = caller(f"the catalog's design {record['id']!r}")("api_make_design", asked)
    values = record["response_values"].get(response) or [None] * len(rows)
    return _campaign(record["title"], design, values), ""


# --------------------------------------------------------------------------- the numbers a source prints for a study
#: The number of the page's fit a check reads, by the kind of check: a key of the fit's summary.
FIT_NUMBERS = {
    "r_squared": "r_squared",
    "r_squared_adj": "r_squared_adj",
    "residual_df": "df_residual",
    "df_model": "df_model",
    "ms_residual": "mse_residual",
    "ss_residual": "ss_residual",
    "ss_regression": "ss_model",
    "ss_total": "ss_total",
    "f_regression": "f_statistic",
    "f_regression_p": "f_p_value",
}
#: The column of the page's analysis of variance a check reads, by the kind of check.
ANOVA_NUMBERS = {
    "anova_sum_sq": "sum_sq",
    "anova_mean_sq": "mean_sq",
    "anova_f": "F",
    "anova_p": "p_value",
    "anova_df": "df",
}
#: The kinds of check a row of the page's coefficients answers.
COEFFICIENT_NUMBERS = {"coefficient", "effect", "std_error", "t_value", "p_value", "ci_low", "ci_high"}
#: The kinds of check the page's comparison of one factor's levels answers.
COMPARISON_NUMBERS = {"tukey", "least_squares_means"}
#: The numbers the page shows of a pair of levels compared: the difference, its interval and its p-value.
PAIR_NUMBERS = {"difference", "ci_low", "ci_high", "half_width", "p", "p_value"}
#: How far the page's own number may sit from a printed one beyond the printed rounding, as a share of it: a fit
#: worked in coded units, as the page's is, and one worked in a source's own units agree to a few millionths.
ARITHMETIC = 1e-6
#: Keys of a check that make its number one the page does not show: a transformed or summarized response, a
#: number worked from settings or read back on another scale, a one-sided test, a categorical factor coded otherwise.
NOT_SHOWN = (
    "summary",
    "transform",
    "settings",
    "squared",
    "complement",
    "exp",
    "log10",
    "back_transform",
    "at",
    "alternative",
    "scale",
    "categorical",
    "sigma",  # a standard error on a known sigma: the page's fit takes the runs' own residual
    "error_estimate",  # on an error estimated outside the fit, likewise
)


def _variable(name: str) -> str:
    """Return the variable a patsy factor reads: ``C(diet, Sum)`` reads diet."""
    found = re.match(r"C\(\s*(\w+)", name)
    return found.group(1) if found else name


def page_terms(
    formula: str, spec: dict[str, Any], block: tuple[str, ...] = (), as_number: frozenset[str] = frozenset()
) -> list[list[str]] | None:
    """Return a source's model, as patsy reads it, as the page's chosen terms; None for one the page cannot fit.

    The page cannot fit a model without an intercept, a numeric factor taken as levels, a transformed factor,
    a square of a categorical factor, or an interaction of four factors or more. A study in blocks is fitted
    with its blocks, so the model must name each of the block's columns as a term of its own, as the page's
    blocks are; a model without them, with only some of them (it fits those as numbers), with a block column
    in an interaction, or with the blocks coded otherwise than to sum to zero (its intercept is then another
    one) is not the page's. A factor the page
    takes as levels that the source records as a number (``as_number``) is the page's only where the model takes it
    as levels, ``C(power)``: ``power`` alone is a line in it, which the page does not fit.
    """
    from patsy import ModelDesc  # noqa: PLC0415 - the docs environment has it

    bootstrap = load_bootstrap()
    factors = {f["name"]: f for f in spec["factors"]}
    categorical = {name for name, f in factors.items() if bootstrap._categorical(f)}
    desc = ModelDesc.from_formula(formula.split("~", 1)[-1])
    if not any(not t.factors for t in desc.rhs_termlist) or all(not t.factors for t in desc.rhs_termlist):
        return None  # no intercept, or the intercept alone
    terms, named_blocks = [], set()
    for term in (t for t in desc.rhs_termlist if t.factors):
        variables = [_variable(f.name()) for f in term.factors]
        if set(variables) & set(block):
            contrast = re.match(r"C\(\s*\w+\s*,\s*(\w+)", term.factors[0].name())
            if len(variables) > 1 or (contrast and contrast.group(1) != "Sum"):
                return None  # the page fits no interaction with its blocks, and codes them to sum to zero
            named_blocks.update(variables)
            continue
        parts = []
        for factor in term.factors:
            name = factor.name()
            square = re.fullmatch(r"I\(\s*(\w+)\s*\*\*\s*2\s*\)", name)
            variable = square.group(1) if square else _variable(name)
            numeric_as_levels = name.startswith("C(") and variable not in categorical
            if variable in categorical and variable in as_number and not name.startswith("C("):
                return None  # the source fits it as a number here
            transformed = not square and not name.startswith("C(") and name != variable
            if variable not in factors or numeric_as_levels or transformed or (square and variable in categorical):
                return None
            parts += [variable, variable] if square else [variable]
        squared = len(parts) == 2 and parts[0] == parts[1]  # a factor named twice is its square
        if not squared and (len(set(parts)) != len(parts) or len(parts) > 3):  # three factors at most
            return None
        terms.append(parts)
    return terms if terms and named_blocks == set(block) else None


def term_part(text: str) -> str:
    """Write one part of a term as a key: ``A²`` and ``I(A ** 2)`` as ``A^2``, ``C(diet, Sum)`` as ``diet``."""
    square = re.fullmatch(r"I\(\s*(\w+)\s*\*\*\s*2\s*\)", text) or re.fullmatch(r"(\w+)²", text)
    return f"{square.group(1)}^2" if square else _variable(text)


def _source_key(source: str) -> list[str]:
    """Return the parts of an analysis-of-variance source as keys, sorted: ``B:A`` as ``[A, B]``."""
    return sorted({term_part(p.strip()) for p in re.split(r"[:·]", source)})


def _level_parts(term: str) -> list[tuple[str, str | None]]:
    """Split a source's term into (factor, level) parts: ``diet[A]:T`` is [(diet, A), (T, None)]."""
    out = []
    for part in re.split(r"[:·]", term):
        level = re.fullmatch(r"(?:C\()?(\w+)(?:,[^\[]*\))?\[(?:S\.)?(.+)\]", part.strip())
        out.append((level.group(1), level.group(2)) if level else (term_part(part.strip()), None))
    return out


def _choices(term: str, spec: dict[str, Any]) -> list[list[tuple[str, float]]] | None:
    """Return, for each part of a source's term, the page's label parts that make it and their signs.

    A level of a categorical factor is its effect, its distance from the average level: the page's coefficient of
    that level, a two-level factor's at -1 or +1, and the last level's minus the sum of the others'.
    """
    bootstrap = load_bootstrap()
    factors = {f["name"]: f for f in spec["factors"]}
    choices = []
    for name, level in _level_parts(term):
        factor = factors.get(name)
        if level is None:
            choices.append([(name, 1.0)])
            continue
        levels = bootstrap._levels_of(factor) if factor and bootstrap._categorical(factor) else []
        at = bootstrap._level_index(level, levels) if levels else None
        if at is None:
            return None
        if len(levels) == 2:  # coded -1 and +1
            choices.append([(name, 1.0 if at else -1.0)])
        elif at < len(levels) - 1:
            choices.append([(f"{name}[{levels[at]}]", 1.0)])
        else:
            choices.append([(f"{name}[{other}]", -1.0) for other in levels[:-1]])
    return choices


def _asked(check: dict[str, Any]) -> dict[str, str] | None:
    """Read what a comparison check asks: its method, the two levels or the level, and the number.

    None for a number the page's comparison does not show, such as the studentized range's percentage point.
    """
    if check["kind"] == "tukey":
        if check["key"] not in PAIR_NUMBERS:
            return None
        return {
            "method": "tukey",
            "head": "pairs",
            "a": str(check["level"]),
            "b": str(check["minus"]),
            "key": check["key"],
        }
    head, _, rest = check["key"].partition(".")
    item, _, key = rest.rpartition(".")
    a, _, b = item.partition(" - ")
    method = check.get("comparisons", "tukey")
    pairs = head == "pairs" and key in PAIR_NUMBERS and method in ("tukey", "dunnett")  # the page's two adjustments
    shown = pairs or (head == "by_level" and key == "mean")
    return {"method": method, "head": head, "a": a, "b": b, "key": key} if shown else None


def _hierarchical(terms: list[list[str]]) -> bool:
    """Say whether a model holds every lower-order part of each of its terms: A and B beside A·B, A beside A².

    Only such a model fits alike in coded units and in the factors' own units.
    """
    held = {tuple(sorted(t)) for t in terms}
    return all(
        sub in held for t in terms for size in range(1, len(t)) for sub in itertools.combinations(sorted(t), size)
    )


def _shown(check: dict[str, Any], entry: dict[str, Any], spec: dict[str, Any]) -> bool:
    """Say whether a check's number is one the page shows for this study."""
    kind = check.get("kind")
    known = kind in ANOVA_NUMBERS or kind in FIT_NUMBERS or kind in COEFFICIENT_NUMBERS or kind in COMPARISON_NUMBERS
    if not known or any(check.get(key) for key in NOT_SHOWN) or check.get("confidence", 0.95) != 0.95:
        return False
    levels = {f["name"] for f in spec["factors"] if load_bootstrap()._categorical(f)}  # each level an effect of its own
    own_units = any(
        f.get("coding") in ("none", "pseudocomponent") and f["name"] not in levels for f in entry["factors"]
    ) or entry["runs"].get("exact")
    if kind in COEFFICIENT_NUMBERS and own_units:
        return False  # the source fits settings in their own units; the page, coded
    if kind in COMPARISON_NUMBERS:  # the page compares the levels of one categorical factor, on no other model
        alone = spec["factors"][0] if len(spec["factors"]) == 1 else None
        model = check["factor"] if kind == "tukey" and not check.get("block") else check.get("model")
        named = alone is not None and model in (alone["name"], f"C({alone['name']})")
        return named and load_bootstrap()._categorical(alone)
    return bool(check.get("model"))


def _reading(
    check: dict[str, Any], spec: dict[str, Any], block: tuple[str, ...], flipped: frozenset[str]
) -> dict[str, Any] | None:
    """Return where on the page's analysis a check's number is read, or None where the page has no such number.

    A factor the source codes high to low (``flipped``) is coded low to high on the page, so a coefficient of a
    term with an odd number of such factors has its sign turned, and each end of its interval is the other's.
    """
    kind = check["kind"]
    if kind in ANOVA_NUMBERS:
        return _anova_reading(check, block)
    if kind in FIT_NUMBERS:
        return {"table": "summary", "field": FIT_NUMBERS[kind]}
    if kind in COEFFICIENT_NUMBERS:
        if any(name in block or name == "Block" for name, _ in _level_parts(check["term"])):
            return None  # the page fits the blocks, but shows no coefficient of theirs
        return _coefficient_reading(check, spec, flipped)
    return _comparison_reading(check, spec)


def _comparison_reading(check: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any] | None:
    """Return the pair of levels, or the level, of the page's comparison a check reads, in the page's labels."""
    asked = _asked(check)
    if asked is None:
        return None
    a, b = _page_label(asked["a"], spec), _page_label(asked["b"], spec)
    levels = load_bootstrap()._levels_of(spec["factors"][0])
    if asked["method"] == "dunnett" and b != str(levels[0]):
        return None  # the page compares with its first level unless the reader picks another control
    return {"table": "comparison", **asked, "a": a, "b": b}


def _page_label(text: str, spec: dict[str, Any]) -> str:
    """Write a level a source names as the page labels it: 160.0 for a factor whose levels read 160, 180, ..."""
    bootstrap = load_bootstrap()
    factor = spec["factors"][0] if len(spec["factors"]) == 1 else None
    levels = bootstrap._levels_of(factor) if factor and bootstrap._categorical(factor) else []
    at = bootstrap._level_index(text, levels) if levels and text else None
    return str(levels[at]) if at is not None else text


def _anova_reading(check: dict[str, Any], block: tuple[str, ...]) -> dict[str, Any] | None:
    """Return the row and column of the page's analysis of variance a check reads; the total's df is the runs less 1."""
    if check["term"] == "Total" and check["kind"] == "anova_df":
        return {"table": "total_df"}
    wanted = _source_key(check["term"])
    if set(wanted) <= set(block):  # the page's row of its blocks, when they are one column
        if len(block) != 1:
            return None
        wanted = ["Block"]
    return {"table": "anova", "source": wanted, "field": ANOVA_NUMBERS[check["kind"]]}


def _coefficient_reading(check: dict[str, Any], spec: dict[str, Any], flipped: frozenset[str]) -> dict[str, Any] | None:
    """Return the rows of the page's coefficients a check reads, each with its sign, and the column; an effect twice."""
    sign = (-1) ** sum(name in flipped for name, _ in _level_parts(check["term"]))
    field = "coefficient" if check["kind"] == "effect" else check["kind"]
    if sign < 0 and field in ("ci_low", "ci_high"):
        field = "ci_high" if field == "ci_low" else "ci_low"
    choices = _choices(check["term"], spec)
    if choices is None:
        return None
    rows = [[[p for p, _ in combo], math.prod(s for _, s in combo)] for combo in itertools.product(*choices)]
    if len(rows) > 1 and field != "coefficient":
        return None  # a sum of coefficients has no row of its own
    unsigned = field in ("std_error", "p_value")
    times = 2 if check["kind"] == "effect" else 1
    return {"table": "coefficients", "rows": rows, "field": field, "sign": 1 if unsigned else sign, "times": times}


def _agreement(check: dict[str, Any], printed: object) -> dict[str, Any] | None:
    """Return the printed number, its bound and the rounding it allows, as the catalog's checks hold a number to it.

    The rule is :func:`~process_improve.experiments.reference_catalogue._agrees`: half a unit in the last digit
    printed, or in ``decimals`` places, times ``of_rounded``; and ``ARITHMETIC`` of the number besides, as the
    page's fit, in coded units, takes another path to the same numbers than the source's or the library's. A
    number printed as an expression, or held to the rounding of the data, is not one the page compares.
    """
    from process_improve.experiments import reference_catalogue as rc  # noqa: PLC0415 - the docs environment has it

    if check.get("expression") or check.get("data_rounding") or isinstance(printed, list | dict):
        return None
    try:
        bound, digits = rc._number(str(printed))
    except ValueError:
        return None
    decimals = check.get("decimals")
    half = rc._tolerance(digits) if decimals is None else 0.5 * 10.0**-decimals
    side = {"<": "<", "<=": "<", "≤": "<", ">": ">", ">=": ">", "≥": ">"}.get(bound or "")
    target = float(digits)
    return {"target": target, "bound": side, "allowed": check.get("of_rounded", 1) * half + ARITHMETIC * abs(target)}


def printed_checks(
    record: dict[str, Any], entry: dict[str, Any], spec: dict[str, Any]
) -> Iterator[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]:
    """Yield each number a source prints for a study that the page shows too, with its check: see printed_numbers."""
    from process_improve.experiments import design_catalog  # noqa: PLC0415 - the docs environment has it
    from process_improve.experiments import reference_catalogue as rc  # noqa: PLC0415

    response = _response_of(record)
    first = next((r["name"] for r in entry.get("responses") or [] if r["name"] in entry["runs"]["columns"]), None)
    block = tuple(design_catalog._block_columns(entry) or ()) if record.get("blocks") else ()
    flipped = frozenset(
        f["name"] for f in record["factors"] if f.get("type") == "numeric" and _page_factor(f) and f["low"] > f["high"]
    )
    levels = {f["name"] for f in spec["factors"] if load_bootstrap()._categorical(f)}
    as_number = frozenset(f["name"] for f in entry["factors"] if f.get("type", "numeric") == "numeric") & levels
    own_units = any(f.get("coding") == "none" and f["name"] not in levels for f in entry["factors"])
    for expected in entry.get("expected", []):
        for check in rc._checks(expected):
            if not _shown(check, entry, spec) or check.get("runs") or (check.get("response") or first) != response:
                continue
            # A comparison names the factor whose levels it compares, bare: levels, however the source records it.
            compared = check["kind"] in COMPARISON_NUMBERS
            model = check["factor"] if check["kind"] == "tukey" else check["model"]
            terms = page_terms(model, spec, block, frozenset() if compared else as_number)
            if terms and own_units and not _hierarchical(terms):
                continue  # fitted in the factors' own units, a model without its lower terms is not the page's
            printed = check.get("printed", expected["value"])
            read, agree = (_reading(check, spec, block, flipped), _agreement(check, printed)) if terms else (None, None)
            if read is None or agree is None:
                continue
            where = expected.get("where") or {}
            number = {
                "what": expected["what"],
                "term": expected.get("term"),
                "printed": str(printed),
                "where": f"p. {where['page']}" if where.get("page") else "",
                "model": terms,
                "read": read,
                "agree": agree,
                "reason": check.get("disagreement") or None,
            }
            yield expected, check, number
            break


def printed_numbers(record: dict[str, Any], entry: dict[str, Any], spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the numbers a source prints for a study that the page shows too, each with where the page reads it.

    Each holds what the number is and where it is printed (``what``, ``term``, ``printed``, ``where``), the model
    it is printed for as the page's terms (``model``), where on the page's analysis of that model the page's own
    number is (``read``), the rule it agrees by (``agree``), and the reason, where the catalog knows the printed
    number not to reproduce (``reason``). A number of another response, or of some of the runs only, is not one
    the page shows; of the checks of one printed number, the first the page shows is kept.
    """
    return [number for _, _, number in printed_checks(record, entry, spec)]


def study_source(record: dict[str, Any], source: dict[str, Any], printed: int = 0) -> dict[str, Any]:
    """Name where a published study comes from, as a study the catalog opens keeps it.

    ``cite`` is the source's citation, ``where`` the place it prints the runs and ``url`` that place's address,
    else the source's; ``catalog`` is the study's id in the catalog, and ``printed`` how many of the numbers its
    source prints the page shows too, which ``catalog/printed/<id>.json`` holds.
    """
    if not re.fullmatch(r"[\w.-]+", record["id"]):
        raise SystemExit(f"The catalog's design {record['id']!r} has an id that cannot name a file.")
    return {
        "cite": source["cite"] or source["title"],
        "where": record["where"] or "",
        "url": record["where_url"] or source["url"] or "",
        "catalog": record["id"],
        "printed": printed,
    }


def write_catalog(out_dir: Path) -> None:
    """Write the catalog: ``catalog/index.json``, a detail file for each source and the rest, the errata and a feed.

    The index holds what the page searches, filters, maps and draws for every design at once, with the
    families, sources and applications it names; a detail file holds what it shows on opening one: its
    factors, coded runs (and the generators the library made them from, where the source prints none),
    results, notes, where its source prints it and that place's address, the measures it is compared on
    and, where the page makes the design, the campaign that opens it, which names its source (see
    :func:`study_source`). ``printed/<id>.json`` holds the numbers a published study's source prints that the
    page shows too (see :func:`printed_numbers`), which Learn reads beside its own.
    ``errata.json`` lists every printed number the library does not reproduce, and ``feed.xml`` is an
    Atom feed of the sources.
    """
    from process_improve.experiments.compare import MEASURES  # noqa: PLC0415 - the docs environment has it
    from process_improve.experiments.design_catalog import (  # noqa: PLC0415
        INDEX_FIELDS,
        catalog_comparisons,
        catalog_errata,
        catalog_families,
        catalog_feed,
        catalog_records,
        catalog_sources,
        catalog_topics,
        shown_where,
    )
    from process_improve.experiments.reference_catalogue import (  # noqa: PLC0415
        reference_designs,
        reference_experiments,
    )

    records = catalog_records()
    comparisons = catalog_comparisons(records)
    sources = catalog_sources()
    entries = {e["name"]: e for e in [*reference_experiments(), *reference_designs()]}
    designs, details, printed = [], {}, {}
    for record in records:
        if record["collection"] == "generated":
            (campaign, reason), regenerable = generated_campaign(record), None
        else:
            campaign, reason, tried = published_campaign(record)
            regenerable = campaign is not None if tried else None
        # A design the page does not make, or makes otherwise, opens with its runs as given; the reason the page
        # did not make it is kept, and the reason it does not open is the given runs' when they cannot be taken.
        opens_as, unmade = ("made", "") if campaign else (None, reason)
        if campaign is None:
            campaign, why = given_campaign(record)
            opens_as, reason = ("given", "") if campaign else (None, why)
        if campaign and record["collection"] == "published":
            entry, results = entries.get(record["id"]), any(v is not None for v in campaign["responses"])
            numbers = printed_numbers(record, entry, campaign["design"]["spec"]) if entry and results else []
            campaign["source"] = study_source(record, sources[record["source"]], len(numbers))
            if numbers:
                printed[record["id"]] = numbers
        shard = record["source"] or "generated"
        designs.append(
            {
                **{key: record[key] for key in INDEX_FIELDS},
                "regenerable": regenerable,
                "open": bool(campaign),
                "detail": shard,
                "compared": record["id"] in comparisons,
            }
        )
        details.setdefault(shard, {})[record["id"]] = {
            "design_text": record["design_text"],
            "factors": record["factors"],
            "responses": record["responses"],
            "coded_runs": record["coded_runs"],
            "runs_from": record.get("runs_from"),
            "blocks": record.get("blocks"),
            "response_values": record["response_values"],
            "details": record["details"],
            "notes": record["notes"],
            "where": shown_where(record["where_full"]),
            "where_url": record["where_url"],
            "spec": record.get("spec"),
            "listed": record.get("listed"),
            "run_loss_model": record["run_loss_model"],
            "leverage": record["leverage"],
            "campaign": campaign,
            "opens_as": opens_as,
            "closed": reason,
            "unmade": unmade,
            "compare": comparisons.get(record["id"]),
        }
    index = {
        "version": CATALOG_VERSION,
        "library": version("process-improve"),
        "fields": [*INDEX_FIELDS, *CATALOG_FIELDS],
        "families": catalog_families(),
        "sources": catalog_sources(),
        "topics": catalog_topics(),
        "measures": [dataclasses.asdict(measure) for measure in MEASURES],
        "designs": designs,
    }
    folder = out_dir / "catalog"
    (folder / "detail").mkdir(parents=True)
    (folder / "printed").mkdir()

    def write(path: Path, data: dict[str, Any]) -> None:
        # The page reads these with JSON.parse, which refuses NaN: a value that is no number stops the build here.
        path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")

    write(folder / "index.json", index)
    for shard, held in details.items():
        write(folder / "detail" / f"{shard}.json", {"version": CATALOG_VERSION, "designs": held})
    for name, numbers in printed.items():
        write(folder / "printed" / f"{name}.json", {"version": CATALOG_VERSION, "printed": numbers})
    write(folder / "errata.json", {"version": CATALOG_VERSION, "errata": catalog_errata()})
    (folder / "feed.xml").write_text(catalog_feed(records), encoding="utf-8")
    write_fields(folder, index)


def write_reproduction(out_dir: Path) -> None:
    """Write ``catalog/reproduction.json``: how closely the library reproduces each case of each source.

    It holds each tier's largest relative difference (``null`` for the last, which has none), the causes the
    catalog records of a difference and of a number not recomputed, those of a difference in which the
    library's value is the right one, the forms a source takes, the sources as the catalog names them with
    the form of each, every case (see
    :func:`~process_improve.experiments.design_catalog.catalog_reproduction`), which
    ``catalog/reproduced/`` draws, and the plain name of what each of their numbers that differ or are not in
    Factorial yet is (see :data:`QUANTITIES`). Each source also carries its verdict (see :func:`book_verdict`),
    and has a page of its own under ``catalog/books/`` (see :func:`write_books`). It is kept apart from
    :func:`write_catalog` because it recomputes the numbers that differ, which takes a minute or two.
    """
    from process_improve.experiments.design_catalog import (  # noqa: PLC0415 - the docs environment has it
        LIBRARY_RIGHT,
        REPRODUCTION_TIERS,
        SOURCE_FORMS,
        catalog_reproduction,
        catalog_sources,
        source_form,
    )
    from process_improve.experiments.reference_catalogue import (  # noqa: PLC0415
        DISAGREEMENT_CAUSES,
        UNCHECKED_CAUSES,
        reference_sources,
    )

    full = reference_sources()
    cases = catalog_reproduction()
    shown = {number["what"] for case in cases for number in [*case["differs"], *case["missing"]]}
    data = {
        "version": CATALOG_VERSION,
        "library": version("process-improve"),
        "tiers": {tier: None if math.isinf(limit) else limit for tier, limit in REPRODUCTION_TIERS.items()},
        "causes": {"differs": DISAGREEMENT_CAUSES, "unchecked": UNCHECKED_CAUSES},
        "library_right": sorted(LIBRARY_RIGHT),
        "forms": SOURCE_FORMS,
        "sources": {
            key: {**{k: source[k] for k in ("short", "title", "cite", "year", "url")}, "form": source_form(full[key])}
            for key, source in catalog_sources().items()
        },
        "cases": cases,
        "quantities": {what: name for what, name in quantity_names().items() if what in shown},
    }
    for key, source in data["sources"].items():
        held = [case for case in cases if case["source"] == key]
        source["verdict"] = book_verdict(held, SOURCE_NOUN.get(source["form"], "the source"))
    (out_dir / "catalog").mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, separators=(",", ":"), allow_nan=False)
    (out_dir / "catalog" / "reproduction.json").write_text(text + "\n", encoding="utf-8")
    write_books(out_dir / "catalog", data)


class FieldGroup(NamedTuple):
    """A kind of design, as a field's page and the planning panel group published experiments."""

    label: str
    plural: str  # as a sentence names them: "Most are full factorials."
    meaning: str
    families: frozenset[str]


#: The kinds of design, in the order a field's page lists them; a family no kind names is "other". The page draws
#: each kind with a shape of its own (``web/field-chart.js``), so the kinds are told apart without their colors.
FIELD_GROUPS = {
    "full": FieldGroup(
        "Full factorial", "full factorials", "Every combination of the factor levels.", frozenset({"full_factorial"})
    ),
    "screening": FieldGroup(
        "Fractional factorial or screening",
        "fractional factorials",
        "A planned part of the combinations, to find the factors that matter.",
        frozenset({"fractional_factorial", "plackett_burman", "supersaturated", "dsd", "orthogonal_array", "omars"}),
    ),
    "surface": FieldGroup(
        "Central composite or Box-Behnken",
        "response surface designs",
        "Extra runs that fit curvature, to find an optimum.",
        frozenset({"ccd", "box_behnken"}),
    ),
    "mixture": FieldGroup("Mixture", "mixture designs", "The ingredients add up to the whole.", frozenset({"mixture"})),
    "other": FieldGroup(
        "Other designs",
        "other designs",
        "Optimal, blocked, split-plot and other designs made for the problem.",
        frozenset(),
    ),
}

#: A field with fewer published experiments than this says that it holds only a few.
FEW_EXPERIMENTS = 8

#: Experiments a field's page lists of each kind before "Show the rest".
LISTED = 5


def field_group(family: str) -> str:
    """Return the kind of design a family belongs to, as :data:`FIELD_GROUPS` names it."""
    return next((key for key, group in FIELD_GROUPS.items() if family in group.families), "other")


def _about(value: float, *, dozen: bool = False) -> str:
    """Write a median as one number, a half rounded up, or ``a dozen`` for 11 to 13 when ``dozen``."""
    whole = math.floor(value + 0.5)
    return "a dozen" if dozen and 11 <= whole <= 13 else str(whole)


def _sentence_case(text: str) -> str:
    return text[:1].upper() + text[1:]


def field_sentence(experiments: list[dict[str, Any]]) -> str:
    """Describe a field's published experiments in a sentence or two, with at most two numbers.

    The typical size is the median number of factors and of runs; the kinds named are the most common, leaving
    out "other designs", which names no kind.
    """
    factors = statistics.median(e["n_factors"] for e in experiments)
    runs = statistics.median(e["n_runs"] for e in experiments)
    size = f"{_about(factors)} {'factor' if _about(factors) == '1' else 'factors'} and {_about(runs, dozen=True)} runs"
    sentence = f"Experiments here usually have about {size}."
    counts = Counter(field_group(e["family"]) for e in experiments)
    ranked = [key for key in FIELD_GROUPS if key != "other" and counts[key]]
    ranked.sort(key=lambda key: -counts[key])
    if ranked and counts[ranked[0]] >= len(experiments) / 2:
        sentence += f" Most are {FIELD_GROUPS[ranked[0]].plural}."
    elif len(ranked) > 1:
        both = f"{FIELD_GROUPS[ranked[0]].plural} and {FIELD_GROUPS[ranked[1]].plural}"
        sentence += f" {_sentence_case(both)} are the most common."
    elif ranked:
        sentence += f" {_sentence_case(FIELD_GROUPS[ranked[0]].plural)} are the most common."
    if len(experiments) < FEW_EXPERIMENTS:
        sentence += " The catalog holds only a few from this field so far."
    return sentence


def field_summaries(designs: list[dict[str, Any]], topics: dict[str, dict[str, str]]) -> dict[str, dict[str, Any]]:
    """Summarize each field's published experiments: its sentence, its chart's points and its experiments by kind.

    An experiment counts when a source prints it, it has factors and runs, and it is a designed experiment, not a
    comparison of samples. A field is an application the catalog names, other than "general", with one at least.
    A point is ``[factors, runs, kind, how many]``: experiments of one size and kind share a point.
    """
    summaries = {}
    for slug, topic in topics.items():
        experiments = [
            d
            for d in designs
            if slug in d["topics"]
            and d["collection"] == "published"
            and d["kind"] in {"experiment", "design"}
            and d["family"] != "comparison"
            and d["n_factors"]
            and d["n_runs"]
        ]
        if slug == "general" or not experiments:
            continue
        points = Counter((e["n_factors"], e["n_runs"], field_group(e["family"])) for e in experiments)
        kinds = {key: [e for e in experiments if field_group(e["family"]) == key] for key in FIELD_GROUPS}
        summaries[slug] = {
            "label": topic["label"],
            "sentence": field_sentence(experiments),
            "points": [[k, n, kind, count] for (k, n, kind), count in sorted(points.items())],
            "kinds": {
                key: sorted(held, key=lambda e: (not e["has_responses"], -(e["year"] or 0), e["title"]))
                for key, held in kinds.items()
                if held
            },
        }
    return summaries


def page_head(*, title: str, description: str, path: str, up: str) -> str:
    """Return a page's ``<head>`` as the catalog's pages write it: ``up`` leads from the page to the site's root."""
    title, description = html.escape(title), html.escape(description)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <meta name="description" content="{description}">
  <link rel="canonical" href="https://factori.al/{path}">
  <link rel="icon" href="{up}favicon.svg" type="image/svg+xml">
  <meta name="theme-color" content="#f5f6f4" media="(prefers-color-scheme: light)">
  <meta name="theme-color" content="#141517" media="(prefers-color-scheme: dark)">
  <script>
    try {{
      const mode = localStorage.getItem("factorial-mode");
      if (mode === "light" || mode === "dark") document.documentElement.dataset.theme = mode;
    }} catch {{
      /* storage refused: the system's mode */
    }}
  </script>
  <meta property="og:type" content="website">
  <meta property="og:site_name" content="process-improve">
  <meta property="og:title" content="{title}">
  <meta property="og:description" content="{description}">
  <meta property="og:url" content="https://factori.al/{path}">
  <meta property="og:image" content="https://factori.al/og-card.png">
  <link rel="stylesheet" href="{up}style.css">
</head>
"""


def _experiment_item(design: dict[str, Any], sources: dict[str, dict[str, Any]], up: str) -> str:
    """One experiment in a field's list: its title, its source and its size, opening it in the catalog."""
    source = sources.get(design["source"], {})
    cited = f"{source.get('short', '')} ({design['year']})" if design["year"] else source.get("short", "")
    size = f"{design['n_factors']} {'factor' if design['n_factors'] == 1 else 'factors'}, {design['n_runs']} runs"
    return (
        f'<li><a href="{up}catalog/#d={html.escape(design["id"])}">'
        f'<span class="field-list__title">{html.escape(design["title"])}</span>'
        f'<span class="field-list__note">{html.escape(cited)} · {size}</span></a></li>'
    )


def field_page(slug: str, summary: dict[str, Any], summaries: dict[str, dict[str, Any]], sources: dict) -> str:
    """Write a field's page: its sentence, the chart of its experiments, the numbers behind them, and the list."""
    up = "../../../"
    label = summary["label"]
    kinds = summary["kinds"]
    sections = []
    for key, held in kinds.items():
        group = FIELD_GROUPS[key]
        items = [_experiment_item(d, sources, up) for d in held]
        rest = (
            f'<details class="field-list__rest"><summary>Show the rest</summary>'
            f'<ul class="field-list">{"".join(items[LISTED:])}</ul></details>'
            if len(items) > LISTED
            else ""
        )
        sections.append(
            f'<section class="field-kind" aria-labelledby="kind-{key}">'
            f'<h2 id="kind-{key}"><span class="field-key field-key--{key}" aria-hidden="true"></span>{group.label}</h2>'
            f'<p class="hint">{group.meaning}</p>'
            f'<ul class="field-list">{"".join(items[:LISTED])}</ul>{rest}</section>'
        )
    rows = "".join(
        f"<tr><th scope='row'>{FIELD_GROUPS[key].label}</th><td class='num'>{len(held)}</td>"
        f"<td class='num'>{statistics.median(d['n_factors'] for d in held):g}</td>"
        f"<td class='num'>{statistics.median(d['n_runs'] for d in held):g}</td></tr>"
        for key, held in kinds.items()
    )
    legend = "".join(
        f'<li><span class="field-key field-key--{key}" aria-hidden="true"></span>{FIELD_GROUPS[key].label}</li>'
        for key in kinds
    )
    others = "".join(
        f'<li><a href="../{other}/">{html.escape(s["label"])}</a></li>'
        for other, s in summaries.items()
        if other != slug
    )
    points = html.escape(json.dumps(summary["points"], separators=(",", ":")))
    return (
        page_head(
            title=f"{label} experiments: Factorial",
            description=summary["sentence"],
            path=f"catalog/fields/{slug}/",
            up=up,
        )
        + f"""<body>
<main class="field-page">
  <p class="about__back"><a href="../"><img src="{up}favicon.svg" alt="" width="28" height="28"> Fields</a></p>
  <h1>{html.escape(label)}</h1>
  <p class="lede">{html.escape(summary["sentence"])}</p>
  <p><a class="button primary" href="{up}?field={slug}">Plan one like these</a></p>
  <figure class="field-chart">
    <svg class="field-chart__svg" data-field-points="{points}" role="img"
      aria-label="The published experiments in {html.escape(label)}, by their number of factors and of runs"></svg>
    <figcaption><ul class="field-chart__legend">{legend}</ul></figcaption>
  </figure>
  <details class="field-page__numbers">
    <summary>Show the numbers</summary>
    <div class="table-scroll"><table>
      <caption class="visually-hidden">The experiments of each kind, with their median size</caption>
      <thead><tr><th scope="col">Kind of design</th><th scope="col" class="num">Experiments</th>
        <th scope="col" class="num">Factors</th><th scope="col" class="num">Runs</th></tr></thead>
      <tbody>{rows}</tbody>
    </table></div>
    <p class="hint">Factors and runs are the medians of each kind.</p>
  </details>
  {"".join(sections)}
  <nav class="field-page__fields" aria-labelledby="other-fields">
    <h2 id="other-fields">Other fields</h2>
    <ul>{others}</ul>
  </nav>
</main>
<script src="{up}field-chart.js" type="module"></script>
</body>
</html>
"""
    )


def fields_page(summaries: dict[str, dict[str, Any]]) -> str:
    """Write the list of fields: each one's name and sentence, leading to its page."""
    items = "".join(
        f'<li><a href="{slug}/"><span class="field-list__title">{html.escape(s["label"])}</span>'
        f'<span class="field-list__note">{html.escape(s["sentence"])}</span></a></li>'
        for slug, s in sorted(summaries.items(), key=lambda kv: kv[1]["label"])
    )
    up = "../../"
    return (
        page_head(
            title="Experiments by field: Factorial",
            description="What others in your field have run: the published experiments of each application.",
            path="catalog/fields/",
            up=up,
        )
        + f"""<body>
<main class="field-page">
  <p class="about__back"><a href="../"><img src="{up}favicon.svg" alt="" width="28" height="28"> Design catalog</a></p>
  <h1>Fields</h1>
  <p class="lede">Choose your field to see what others in it have run: their size, and the kinds of design.</p>
  <ul class="field-list">{items}</ul>
</main>
</body>
</html>
"""
    )


def write_fields(folder: Path, index: dict[str, Any]) -> None:
    """Write ``fields/`` under the catalog: a page per field, the list of fields, and ``fields.json``.

    ``fields.json`` holds each field's name, sentence and chart points, which the planning panel reads.
    """
    summaries = field_summaries(index["designs"], index["topics"])
    (folder / "fields").mkdir()
    (folder / "fields" / "index.html").write_text(fields_page(summaries), encoding="utf-8")
    for slug, summary in summaries.items():
        (folder / "fields" / slug).mkdir()
        page = field_page(slug, summary, summaries, index["sources"])
        (folder / "fields" / slug / "index.html").write_text(page, encoding="utf-8")
    panel = {slug: {k: s[k] for k in ("label", "sentence", "points")} for slug, s in summaries.items()}
    text = json.dumps({"version": CATALOG_VERSION, "fields": panel}, separators=(",", ":"), allow_nan=False)
    (folder / "fields.json").write_text(text + "\n", encoding="utf-8")


#: The states a printed number is in, in the order of the reproduction page's bar, as ``STATES`` in
#: web/reproduced-logic.js names them. ``gap`` is apart from the rest: its numbers are not recomputed.
STATES = {
    "match": "Matches the book",
    "known": "Differs, and we know why",
    "quiz": "Multiple choice, wrong on purpose",
    "open": "Differs, reason not known yet",
    "gap": "Not in Factorial yet",
}

#: The state of a number that differs, by its cause, as ``REASONS`` in web/reproduced-logic.js has it.
CAUSE_STATE = {
    "source_rounding": "known",
    "source_error": "known",
    "method": "known",
    "library": "known",
    "incorrect_option": "quiz",
    "unexplained": "open",
}

#: A plain name for each quantity the catalog records a number of (its ``what``), for the numbers a page shows:
#: those that differ and those not in Factorial yet. ``write_reproduction`` passes the names its cases use on to
#: the reproduction page. The catalog's "other" has none: its term says what it is.
QUANTITIES = WEB_SRC / "quantities.json"

#: What a book's page calls its source, by the source's form.
SOURCE_NOUN = {"book": "the book", "paper": "the paper", "other": "the source"}

#: A book's page groups its examples by a hundred pages when it has more than this many.
GROUPED = 12

#: The clause of a reason that names what the library lacks, as ``missingKey`` in web/reproduced-logic.js reads it.
LACKS = re.compile(r"\bthe library (?:has no|does not|cannot|lacks|makes no|offers no|works)\b[^;:]*", re.IGNORECASE)


def number_state(number: dict[str, Any]) -> str:
    """Return the state of a number that differs, from its cause; a cause not known here is a reason not known."""
    return CAUSE_STATE.get(number["cause"], "open")


def example_state(case: dict[str, Any]) -> str:
    """Return the state an example is in, as ``caseState`` in web/reproduced-logic.js does.

    It is the state of its number that comes last in the order of :data:`STATES`, the bar's order. So an example
    matches the book only when every number Factorial worked again does, and a reason not known yet is never hidden
    behind a known one. Its numbers not in Factorial yet are apart from those worked again: they leave it as it is.
    """
    order = list(STATES)
    return max((number_state(n) for n in case["differs"]), key=order.index, default="match")


def number_states(cases: list[dict[str, Any]]) -> Counter[str]:
    """Count the printed numbers of ``cases`` by state, as ``byState(tally(cases))`` in web/reproduced-logic.js."""
    counts: Counter[str] = Counter()
    for case in cases:
        counts["match"] += case["checked"] - len(case["differs"])
        counts["gap"] += case.get("unchecked", {}).get("library_gap", 0)
        counts.update(number_state(n) for n in case["differs"])
    return counts


def book_verdict(cases: list[dict[str, Any]], noun: str) -> str:
    """Say in words how closely Factorial gives a source's answers, from the share of its examples in each tier.

    Exact or within 1% counts as giving the answer; a difference of more than 5% in more than one example in
    twenty keeps the verdict from the first level. Where any number differs, the verdict says why, as far as
    the catalog knows.
    """
    tiers = Counter(case["tier"] for case in cases if case["tier"])
    total = sum(tiers.values())
    if not total:
        return f"Factorial does not check {noun}'s answers yet."
    close = (tiers["reproduced"] + tiers["within_1"]) / total
    if close >= 0.85 and tiers["not_reproduced"] <= 0.05 * total:
        verdict = f"Factorial gives {noun}'s answers."
    elif close >= 0.7:
        verdict = f"Factorial gives {noun}'s answers, with a few differences."
    elif close >= 0.5:
        verdict = f"Factorial gives most of {noun}'s answers."
    else:
        verdict = f"Factorial gives some of {noun}'s answers."
    causes = {number["cause"] for case in cases for number in case["differs"]}
    if not causes:
        return verdict
    reasons = [f"some are misprints in {noun}"] if "source_error" in causes else []
    if "unexplained" in causes:
        reasons.append("for some the reason is not known yet")
    return f"{verdict} Where they differ, this page says why{': ' + ', and '.join(reasons) if reasons else ''}."


def first_page(where: str | None) -> int | None:
    """Return the first page a place in a source names (``"pp. 25-47; Table 2.1"`` is 25), or ``None``."""
    found = re.search(r"\bpp?\.\s*(\d+)", where or "")
    return int(found.group(1)) if found else None


def as_printed(found: str, printed: object) -> str:
    """Write Factorial's value to the printed value's decimals, or to more where those would hide the difference."""
    plain = printed.replace(",", "") if isinstance(printed, str) else ""
    if not re.fullmatch(r"-?\d+(\.\d+)?", plain):
        return found
    try:
        value = float(found)
    except ValueError:
        return found
    decimals = len(plain.partition(".")[2])
    return next((f"{value:.{p}f}" for p in range(decimals, decimals + 4) if f"{value:.{p}f}" != plain), found)


def missing_key(reason: str) -> str:
    """Return what a number not in Factorial yet waits on, as ``missingKey`` in web/reproduced-logic.js groups them."""
    found = LACKS.search(reason)
    clause = re.sub(r"[,.]$", "", found.group(0).strip()) if found else ""
    return _sentence_case(clause) if len(clause.split()) >= 6 else reason


@functools.cache
def quantity_names() -> dict[str, str]:
    """Return the plain name of each quantity a page shows a number of, from :data:`QUANTITIES`."""
    return json.loads(QUANTITIES.read_text(encoding="utf-8"))


def _quantity(number: dict[str, Any]) -> str:
    """Name a number's quantity in a few words, as ``quantity`` in web/reproduced-logic.js does.

    The words are its plain name and its term: its term alone where the catalog calls it "other", and the
    catalog's own word in place of a name it has none for.
    """
    what = number["what"]
    name = "" if what == "other" else quantity_names().get(what, str(what or "").replace("_", " "))
    return _sentence_case(": ".join(p for p in (name, number["term"]) if p))


def _pages(pages: list[int]) -> str:
    """Write the pages a group of numbers is on: ``p. 85``, ``pp. 47, 107 and 154``, or the first three and more."""
    held = sorted(set(pages))
    if not held:
        return ""
    if len(held) == 1:
        return f"p. {held[0]}"
    shown = ", ".join(map(str, held[:3])) if len(held) > 3 else f"{', '.join(map(str, held[:-1]))} and {held[-1]}"
    return f"pp. {shown}{' and more' if len(held) > 3 else ''}"


def _case_link(case: dict[str, Any], up: str) -> str:
    return html.escape(f"{up}catalog/reproduced/#src={case['source']}&case={case['id']}")


def _rest(items: list[str], tag: str = "ul", css: str = "field-list") -> str:
    """List the first :data:`LISTED` items, and the rest behind "Show the rest"."""
    rest = (
        f'<details class="field-list__rest"><summary>Show the rest</summary>'
        f'<{tag} class="{css}">{"".join(items[LISTED:])}</{tag}></details>'
        if len(items) > LISTED
        else ""
    )
    return f'<{tag} class="{css}">{"".join(items[:LISTED])}</{tag}>{rest}'


def _state_key(state: str) -> str:
    """Return a state's mark, as the reproduction page draws it: a square in its color, hatched or empty for two."""
    return f'<span class="statekey" data-state="{state}" aria-hidden="true"></span>'


def _example_item(case: dict[str, Any], where: str, up: str) -> str:
    state = example_state(case)
    note = " · ".join(
        p for p in (_sentence_case(str(case["kind"] or "").replace("-", " ")), where.split("; ", maxsplit=1)[0]) if p
    )
    return (
        f'<li><a class="book-row" href="{_case_link(case, up)}"><span class="book-example">'
        f'<span class="field-list__title">{html.escape(case["title"])}</span>'
        f'<span class="field-list__note">{html.escape(note)}</span></span>'
        f'<span class="book-status">{_state_key(state)}{STATES[state]}</span></a></li>'
    )


def _state_legend(states: list[str]) -> str:
    keys = "".join(f"<li>{_state_key(state)}{STATES[state]}</li>" for state in states)
    return f'<ul class="states">{keys}</ul>'


def _state_bar(cases: list[dict[str, Any]], *, legend: bool = True) -> str:
    """Draw a source's printed numbers as a bar by state, as its row on the reproduction page does, with its legend."""
    counts = number_states(cases)
    held = [state for state in STATES if counts[state]]
    parts = "".join(
        f'<span class="statebar__part" data-state="{s}" style="flex-grow: {counts[s]}"></span>' for s in held
    )
    return f'<div class="statebar" aria-hidden="true">{parts}</div>{_state_legend(held) if legend else ""}'


def _examples(cases: list[dict[str, Any]], where: dict[str, str], up: str) -> str:
    """List a source's examples in page order: by a hundred pages, each behind its heading, when there are many."""
    held = sorted((c for c in cases if c["tier"]), key=lambda c: first_page(where.get(c["id"])) or math.inf)
    items = [(first_page(where.get(c["id"])), _example_item(c, where.get(c["id"], ""), up)) for c in held]
    if len(items) <= GROUPED:
        return f'<ul class="field-list">{"".join(item for _, item in items)}</ul>'
    groups = []
    for hundred, group in itertools.groupby(items, key=lambda item: None if item[0] is None else item[0] // 100):
        label = "Elsewhere" if hundred is None else f"Pages {max(1, hundred * 100)} to {hundred * 100 + 99}"
        listed = "".join(item for _, item in group)
        groups.append(
            f'<details class="book-group"><summary>{label}</summary><ul class="field-list">{listed}</ul></details>'
        )
    return "".join(groups)


def _misprints(cases: list[dict[str, Any]], up: str) -> list[str]:
    """List the numbers a source misprints, by page: each with what it prints, what its own data give, and why."""
    held = [(case, n) for case in cases for n in case["differs"] if n["cause"] == "source_error"]
    held.sort(key=lambda pair: first_page(pair[1]["where"]) or math.inf)
    return [
        f'<li class="misprint"><p class="misprint__head"><a href="{_case_link(case, up)}">'
        f'{html.escape(_quantity(n))}</a><span class="field-list__note">{html.escape(n["where"] or "")}</span></p>'
        f"{_misprint_values(n)}"
        f'<p class="field-list__note">{html.escape(_sentence_case(n["reason"]))}</p></li>'
        for case, n in held
    ]


def _misprint_values(number: dict[str, Any]) -> str:
    """Set what a book prints beside what its data give; a table is left to its reason, which names the cell."""
    if not isinstance(number["printed"], str):
        return ""
    printed, found = html.escape(number["printed"]), html.escape(as_printed(number["found"], number["printed"]))
    book, data = f"<span>Book <strong>{printed}</strong></span>", f"<span>Data <strong>{found}</strong></span>"
    return f'<p class="book-values">{book}{data}</p>'


def _lacking(cases: list[dict[str, Any]]) -> list[str]:
    """List what a source prints that Factorial cannot compute yet, by what it lacks, the most numbers first."""
    lacking: dict[str, list[int]] = {}
    for case in cases:
        for number in case["missing"]:
            page = first_page(number["where"])
            lacking.setdefault(missing_key(number["reason"]), []).extend([] if page is None else [page])
    return [
        f'<li><span class="field-list__title">{html.escape(_sentence_case(key))}</span>'
        f'<span class="field-list__note">{_pages(pages)}</span></li>'
        for key, pages in sorted(lacking.items(), key=lambda kv: -len(kv[1]))
    ]


def book_page(source: dict[str, Any], cases: list[dict[str, Any]], where: dict[str, str]) -> str:
    """Write a source's page: its verdict, its examples in page order, its misprints, and what Factorial lacks.

    ``source`` is as ``reproduction.json`` holds it, with its ``verdict`` (:func:`book_verdict`) and its ``key``.
    """
    up = "../../../"
    noun = SOURCE_NOUN.get(source["form"], "the source")
    examples, errata, missing = _examples(cases, where, up), _misprints(cases, up), _lacking(cases)
    sections = [
        (
            "examples",
            "Examples",
            (
                f"Each example, and how its numbers compare with {noun}. "
                "An example matches only when every number Factorial worked again does."
            ),
            examples,
        ),
        (
            "misprints",
            "Misprints",
            f"Misprints found in {noun}, by page. Each shows what {noun} prints and what its own data give.",
            _rest(errata, "ol", "misprints") if errata else "",
        ),
        (
            "not-yet",
            "Not yet",
            f"Answers {noun} prints that Factorial cannot compute yet, by what it lacks.",
            _rest(missing, "ul", "field-list card-list") if missing else "",
        ),
    ]
    held = [section for section in sections if section[3]]
    jump = "".join(f'<a href="#{key}">{title}</a>' for key, title, _, _ in held)
    body = "".join(
        f'<section class="book-section" id="{key}" aria-labelledby="{key}-title">'
        f'<h2 id="{key}-title">{title}</h2><p class="hint">{hint}</p>{content}</section>'
        for key, title, hint, content in held
    )
    verdict = source["verdict"]
    numbers = html.escape(f"{up}catalog/reproduced/#src={source['key']}")
    return (
        page_head(
            title=f"{source['short']} ({source['year']}): Factorial",
            description=verdict,
            path=f"catalog/books/{source['key']}/",
            up=up,
        )
        + f"""<body>
<main class="field-page book-page">
  <p class="about__back"><a href="../"><img src="{up}favicon.svg" alt="" width="28" height="28"> Books</a></p>
  <p class="book-page__by">{html.escape(source["short"])} · {source["year"]}</p>
  <h1>{html.escape(source["title"])}</h1>
  {_state_bar(cases)}
  <p class="hint">The bar holds the numbers {noun} prints that Factorial worked again, and those not in it yet.</p>
  <p class="lede">{html.escape(verdict)}</p>
  <p><a class="button" href="{numbers}">Search {noun}'s cases</a></p>
  <nav class="book-page__jump" aria-label="On this page">{jump}</nav>
  {body}
</main>
</body>
</html>
"""
    )


def books_page(sources: dict[str, dict[str, Any]], by_source: dict[str, list[dict[str, Any]]], forms: dict) -> str:
    """Write the list of sources, by form: each one's name, verdict and bar, leading to its page."""
    up = "../../"
    groups = []
    for form, label in forms.items():
        items = [
            f'<li><a href="{key}/"><span class="field-list__note">{html.escape(s["short"])} · {s["year"]}</span>'
            f'<span class="field-list__title">{html.escape(s["title"])}</span>'
            f"{_state_bar(by_source[key], legend=False)}"
            f'<span class="field-list__note">{html.escape(s["verdict"].split(". ")[0].rstrip("."))}.</span></a></li>'
            for key, s in sorted(sources.items(), key=lambda kv: kv[1]["short"])
            if s["form"] == form and by_source.get(key)
        ]
        if items:
            listed = f'<ul class="field-list">{"".join(items)}</ul>'
            groups.append(f'<section class="book-section"><h2>{html.escape(label)}</h2>{listed}</section>')
    return (
        page_head(
            title="Books: Factorial",
            description="Each book and paper in the design catalog, and how closely Factorial gives its answers.",
            path="catalog/books/",
            up=up,
        )
        + f"""<body>
<main class="field-page book-page">
  <p class="about__back"><a href="../"><img src="{up}favicon.svg" alt="" width="28" height="28"> Design catalog</a></p>
  <h1>Books</h1>
  <p class="lede">Choose a book to see its examples, the misprints found in it, and how closely Factorial gives its
    answers.</p>
  <p class="hint">Each bar holds the numbers a source prints that Factorial worked again, and those not in it yet.</p>
  {_state_legend(list(STATES))}
  {"".join(groups)}
</main>
</body>
</html>
"""
    )


def write_books(folder: Path, data: dict[str, Any]) -> None:
    """Write ``books/`` under the catalog: a page for each source with a case, and the list of them.

    A case's place in its source is read from ``index.json`` beside it, which :func:`write_catalog` writes;
    without it the examples are listed in the catalog's order.
    """
    index = folder / "index.json"
    where = (
        {d["id"]: d["where"] for d in json.loads(index.read_text(encoding="utf-8"))["designs"]}
        if index.is_file()
        else {}
    )
    by_source: dict[str, list[dict[str, Any]]] = {}
    for case in data["cases"]:
        by_source.setdefault(case["source"], []).append(case)
    (folder / "books").mkdir()
    (folder / "books" / "index.html").write_text(
        books_page(data["sources"], by_source, data["forms"]), encoding="utf-8"
    )
    for key, cases in by_source.items():
        (folder / "books" / key).mkdir()
        page = book_page({**data["sources"][key], "key": key}, cases, where)
        (folder / "books" / key / "index.html").write_text(page, encoding="utf-8")


SITE = "https://factori.al/"

#: Where llms.txt sends a reader beyond the site's own pages, each with what is there.
ELSEWHERE = (
    ("Every feature, as Markdown", f"{SITE}FEATURES.md", "What the app does, point by point, with its limits."),
    (
        "Use it from an AI assistant",
        "https://kgdunn.github.io/process-improve/user_guide/ai_assistants.html",
        "The same methods as tools an assistant calls, on your own computer or your company's.",
    ),
    (
        "The Python package",
        "https://kgdunn.github.io/process-improve/",
        "The documentation of process-improve, which does the app's calculations.",
    ),
    ("The source code", "https://github.com/kgdunn/process-improve", "Open source, under the MIT license."),
    ("The book", BOOK, "Process Improvement using Data, the textbook the package accompanies."),
)


class _Head(HTMLParser):
    """Read what a page says of itself in its head: its title, description and address, and whether it is listed.

    A page's tags are read as a browser reads them, whatever the order of their attributes and wherever a line
    ends, so a page is not listed, or left out, for how its head is laid out.
    """

    def __init__(self) -> None:
        super().__init__()
        self.title = self.description = self.canonical = None
        self.listed = True  # until its robots tag asks for it to be left out
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        said = dict(attrs)
        name, content = (said.get("name") or "").lower(), said.get("content") or ""
        if tag == "title":
            self._in_title, self.title = True, ""
        elif tag == "meta" and name == "description":
            self.description = " ".join(content.split())
        elif tag == "meta" and name == "robots" and "noindex" in content.lower():
            self.listed = False
        elif tag == "link" and "canonical" in (said.get("rel") or "").lower().split():
            self.canonical = said.get("href")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data


def site_pages(out_dir: Path) -> list[dict[str, str]]:
    """Return every page of the built site that a search engine should list, in the order of their addresses.

    A page is listed when the address it gives as its own (its canonical link) is where the site serves it, and it
    does not ask to be left out. So a page that forwards to another is not listed, and neither is a page with no
    canonical link. Each is its ``path`` in the site, its ``address``, its ``title`` and its ``description``.
    """
    pages = []
    for file in out_dir.rglob("*.html"):
        path = file.relative_to(out_dir).as_posix()
        address = SITE + path.removesuffix("index.html")
        head = _Head()
        head.feed(file.read_text(encoding="utf-8"))
        if head.canonical != address or not head.listed:
            continue
        title = " ".join((head.title or "").split())
        if not title or not head.description:
            raise ValueError(f"{path} gives its address but no title or no description: a search engine shows both")
        pages.append({"path": path, "address": address, "title": title, "description": head.description})
    return sorted(pages, key=lambda page: page["address"])


def sitemap(pages: list[dict[str, str]], changed: str | None) -> str:
    """Return the site's sitemap: the address of each page, with the moment of the build's commit when it is known."""
    lastmod = f"<lastmod>{changed}</lastmod>" if changed else ""
    urls = "\n".join(f"  <url><loc>{html.escape(page['address'])}</loc>{lastmod}</url>" for page in pages)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n{urls}\n</urlset>\n'
    )


def llms_txt(pages: list[dict[str, str]]) -> str:
    """Return the site's ``llms.txt`` (llmstxt.org): what Factorial is, for a language model asked about it.

    Its words are those of ``web/FEATURES.md``, which the tests hold to the app: the paragraph under the title, and
    the points of "In one minute". Under them, the pages the app's files include (the catalog's pages, a field or a
    book each, are in the sitemap) with each page's own description, and where to read more.
    """
    features = (WEB_SRC / "FEATURES.md").read_text(encoding="utf-8")
    summary = " ".join(features.split("\n\n")[1].split()).replace("<https://factori.al/>", SITE)
    minute = features.split("\n## In one minute\n", 1)[1].split("\n## ", 1)[0].strip()
    own = [page for page in pages if page["path"] in APP_FILES]
    listed = [f"- [{page['title']}]({page['address']}): {page['description']}" for page in own]
    more = [f"- [{name}]({address}): {what}" for name, address, what in ELSEWHERE]
    parts = ["# Factorial", f"> {summary}", minute, "## Pages", "\n".join(listed), "## Optional", "\n".join(more)]
    return "\n\n".join(parts) + "\n"


def write_for_crawlers(out_dir: Path) -> None:
    """Write what a crawler asks a site for: ``sitemap.xml``, ``robots.txt``, which names it, and ``llms.txt``.

    They are written from the pages already in ``out_dir``, so they are written after them.
    """
    pages = site_pages(out_dir)
    (out_dir / "sitemap.xml").write_text(sitemap(pages, committed_at(commit())), encoding="utf-8")
    (out_dir / "robots.txt").write_text(f"User-agent: *\nAllow: /\n\nSitemap: {SITE}sitemap.xml\n", encoding="utf-8")
    (out_dir / "llms.txt").write_text(llms_txt(pages), encoding="utf-8")


def assemble(out_dir: Path, dist: Path = ROOT / "dist" / "web", *, service_worker: bool = True) -> str:
    """Copy the app, a wheel freshly built in ``dist``, the book's examples and the worked example into ``out_dir``.

    The wheel and the archive of the page's own Python share a folder named by the digest of both. Return the
    wheel's name. ``demo.json`` is written last, so its presence says the app is complete.

    ``service_worker`` says whether the app keeps a copy of itself on the reader's device for use without a
    network (``web/sw.js``, ``web/offline.js``). Without it the build is the way out, should a worker ever serve a
    page wrongly: ``sw.js`` is ``web/sw-retire.js``, which a browser that has the worker fetches at the reader's
    next visit and which deletes the copies and unregisters, and the manifest tells the page to register none.
    """
    shutil.rmtree(out_dir, ignore_errors=True)
    (out_dir / "wheels").mkdir(parents=True)
    for name in APP_FILES:
        (out_dir / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(WEB_SRC / name, out_dir / name)
    if not service_worker:  # a browser that has the worker asks for sw.js at the next visit, and gets its retirement
        shutil.copy2(WEB_SRC / "sw-retire.js", out_dir / "sw.js")
    wheel, glue, python = build_wheel(dist), dist / GLUE, runtime()["python"]
    compiled = [for_the_browser(wheel, python), glue_archive(glue, python)]
    folder = hashlib.sha256(wheel.read_bytes() + glue.read_bytes()).hexdigest()[:16]
    (out_dir / "wheels" / folder).mkdir()
    for built in (wheel, glue):
        shutil.copy2(built, out_dir / "wheels" / folder / built.name)
    from plotly.offline import get_plotlyjs_version  # noqa: PLC0415 - the docs environment has plotly

    manifest = {
        "wheel": f"{folder}/{wheel.name}",
        "glue": f"{folder}/{glue.name}",
        "bytecode": python if all(compiled) else None,  # the Python the app's own modules are compiled for
        "service_worker": service_worker,
        "commit": commit(),
        "committed": committed(commit()),
        "committed_at": committed_at(commit()),
        "plotly": version("plotly"),
        "plotly_js": get_plotlyjs_version(),
        "plotly_js_integrity": plotly_js_integrity(),
        "on_demand": exact_files(on_demand_pins(version("plotly")), python),
    }
    (out_dir / "wheels" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_book(out_dir)
    write_catalog(out_dir)
    write_reproduction(out_dir)
    write_review(out_dir)
    write_for_crawlers(out_dir)
    (out_dir / "demo.json").write_text(json.dumps(worked_example(), separators=(",", ":")) + "\n", encoding="utf-8")
    return wheel.name


def plotly_js_integrity() -> str:
    """Return the SHA-384 of the Plotly.js the Python plotly package ships, as a script's ``integrity`` takes it.

    jsDelivr serves the same bytes for the same version, so the page (web/charts.js) loads Plotly.js from there
    pinned to this digest, and the browser refuses any other copy.
    """
    import plotly  # noqa: PLC0415 - the docs environment has plotly

    script = (Path(plotly.__file__).parent / "package_data" / "plotly.min.js").read_bytes()
    return "sha384-" + base64.b64encode(hashlib.sha384(script).digest()).decode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--out", type=Path, default=ROOT / "dist" / "web-app", help="output directory")
    parser.add_argument("--serve", action="store_true", help="serve the result over HTTP afterwards")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--no-service-worker",
        action="store_true",
        help="build an app that retires the service worker, and the copy it keeps, in every reader's browser",
    )
    args = parser.parse_args()

    wheel = assemble(args.out, service_worker=not args.no_service_worker)
    print(f"Assembled {args.out} with {wheel}")
    if args.serve:
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(args.out))
        print(f"Serving on http://localhost:{args.port}/")
        http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler).serve_forever()


if __name__ == "__main__":
    main()
