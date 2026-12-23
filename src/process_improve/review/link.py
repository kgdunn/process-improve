"""Make the link that opens a review's data in Factorial (https://factori.al/), as a study with its results.

The study is packed after the ``#``, which a browser sends to no server (``web/campaign.js``,
``LINK_KEY``). The runs are the ones the review's main fit used: the ``analyze_experiment`` call that
the most claims cite. A plan has no results to fit, so its link opens the planned runs: those of the
design the review evaluated. The study itself is built by the app's own code, so the page checks and
opens it as it opens any link.

Usage
-----
::

    python -m process_improve.review link review.json trace.jsonl [repository]

It prints the link, or the reason there is none.

shortcut: the app's study builder is not in the installed package, so this needs a checkout of the
process-improve repository (by default, the one this file is in). A review made in the browser has
the app itself beside it, and makes its link there. Move the builder into the package when a review
made from a shell, with the package installed, needs its link, and drop the argument.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType
from typing import Any

from process_improve.experiments.app_link import SITE, STUDY_KEY, packed

#: The checkout this file is in, three folders up. An installed package has none there: ``link`` then answers
#: that the study builder is absent.
REPOSITORY = Path(__file__).resolve().parents[3]
BLOCK_NAMES = {"block", "blocks", "day", "replicate", "rep"}
#: Columns the tools read as the order of the runs or their whole plots, and never as a factor.
NOT_FACTORS = {"RunOrder", "WholePlot"}
#: Why a review has no link: it checked no table of runs; or the app did not take its runs, and said why.
NO_RUNS = "the review checked no table of runs, so there is no study to open"
REFUSED = "Factorial does not open these runs"


def load(path: Path) -> ModuleType:
    """Load a script of the repository as a module: the build, which holds the app's study builder."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        msg = f"{path} could not be loaded"
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def main_fit(review: dict[str, Any], calls: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the fit to open: the analyze_experiment call the most claims cite, else the last one made."""
    fits = [c for c in calls if c["tool"] == "analyze_experiment" and c["input"].get("response_column")]
    fits = [c for c in fits if c["input"].get("design_matrix") and c.get("outcome", "ok") == "ok"]
    cited = Counter(c["recomputed"]["call"] for c in review["claims"] if c.get("recomputed"))
    return max(fits, key=lambda c: (cited[c["id"]], calls.index(c)), default=None)


def number(text: object) -> float | None:
    """Read a level the review wrote as text; None when it is a label."""
    try:
        return float(text)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def in_code(values: list[float], low: float, high: float) -> bool:
    """Whether settings are coded, -1 for ``low`` and +1 for ``high``, and not in the units of ``low`` and ``high``.

    The record of a call does not say which. A design is run at its low and its high level, so the scale is the one
    whose two levels the settings come closest to, as a fraction of the range between them. When both scales' levels
    are among the settings, it is the one whose middle is the middle of the settings; then the document's units.
    """

    def misfit(first: float, last: float) -> tuple[float, float]:
        span = abs(last - first) or 1.0
        to_levels = sum(min(abs(v - level) for v in values) for level in (first, last))
        off_centre = abs(min(values) + max(values) - first - last)
        return round(to_levels / span, 6), round(off_centre / span, 6)

    return misfit(-1, 1) < misfit(low, high)


def factor_of(column: str, values: list[Any], read: dict[str, Any] | None) -> tuple[dict[str, Any], list[Any]]:
    """Return the app's factor for one column of the runs, and its settings in the factor's own units.

    ``read`` is the factor as the review read it. A coded column is put back in its units (see :func:`in_code`), its
    axial runs beyond -1 and +1 too.
    """
    name, units = (read["name"], read.get("units") or "") if read else (column, "")
    name = re.sub(r"\W+", "_", name).strip("_") or "factor"  # the app takes names that can name a column
    numeric = all(isinstance(v, int | float) and not isinstance(v, bool) for v in values)
    low, high = (number(read["low"]), number(read["high"])) if read else (None, None)
    if numeric and low is not None and high is not None:
        if in_code(values, low, high):
            values = [(low + high) / 2 + v * (high - low) / 2 for v in values]
    elif numeric and read and {-1, 1} >= set(values):  # a coded column of a factor with two labels
        values = [read["low"] if v < 0 else read["high"] for v in values]
        numeric = False
    if numeric:
        return {"name": name, "low": min(values), "high": max(values), "units": units}, values
    return {"name": name, "type": "categorical", "levels": list(dict.fromkeys(values)), "units": ""}, values


def runs_to_open(review: dict[str, Any], calls: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str | None] | None:
    """Return the runs a link opens and the column of their results: the main fit's, else the widest design checked.

    A plan has no results, so no fit: its runs are those of the design the review evaluated, and the column is None.
    The widest table is the whole design; a call that probes one column of it is not. The later call wins a tie.
    """
    if fit := main_fit(review, calls):
        return fit["input"]["design_matrix"], fit["input"]["response_column"]
    tables = [
        c["input"].get("design_matrix")
        for c in calls
        if c["tool"] == "evaluate_design" and c.get("outcome", "ok") == "ok"
    ]
    tables = [t for t in tables if isinstance(t, list) and t and isinstance(t[0], dict)]
    return (max(reversed(tables), key=lambda t: len(t[0])), None) if tables else None


def given_design(
    rows: list[dict[str, Any]], response: str | None, factors_read: list[dict[str, Any]], named: str = "response"
) -> dict[str, Any]:
    """Describe the runs to the app: each factor with the name and units the review read, and the blocks.

    ``response`` is the column of the results, which is no factor; ``named`` is what the app calls the response.
    """
    read = {f.get("column") or f["name"]: f for f in factors_read}
    columns = [k for k in rows[0] if k != response and k not in NOT_FACTORS]
    block = next((k for k in columns if k.lower() in BLOCK_NAMES), None)
    made = [factor_of(k, [row[k] for row in rows], read.get(k)) for k in columns if k != block]
    asked: dict[str, Any] = {
        "design_type": "given",
        "factors": [factor for factor, _ in made],
        "response": re.sub(r"\W+", "_", named).strip("_") or "response",
        "runs": [list(run) for run in zip(*(values for _, values in made), strict=True)],
    }
    if block:
        order = list(dict.fromkeys(row[block] for row in rows))
        asked["blocks"] = [order.index(row[block]) + 1 for row in rows]
    return asked


def asked_of(
    review: dict[str, Any], rows: list[dict[str, Any]], response: str | None
) -> tuple[dict[str, Any], list[Any], str]:
    """Return what the app is asked to make of the runs a link opens, the result of each, and what the link says.

    ``rows`` and ``response`` are what :func:`runs_to_open` gave. The app's own code makes the design: from a
    checkout here (:func:`link`), and in a browser's tab where the page has it (``web/second-opinion/bootstrap.py``).
    """
    named = response or next((r["name"] for r in review["reading"]["responses"]), "response")
    asked = given_design(rows, response, review["reading"]["factors"], named)
    results = [row[response] for row in rows] if response else [None] * len(rows)
    return asked, results, f"{len(rows)} runs" if response else f"{len(rows)} planned runs"


def pack(study: dict[str, Any], site: str = SITE) -> str:
    """Pack a study as the page's link does, after the address of the app."""
    return f"{site}{STUDY_KEY}{packed(study)}"


def link(
    review: dict[str, Any], calls: list[dict[str, Any]], repository: Path = REPOSITORY, site: str = SITE
) -> tuple[str | None, str]:
    """Return the link and how many runs it opens; or None and the reason there is no link."""
    found = runs_to_open(review, calls)
    if found is None:
        return None, NO_RUNS
    build_script = repository / "scripts" / "build_web_app.py"
    if not build_script.is_file():
        return None, f"the app's study builder is not at {build_script}: give a checkout of the repository"
    build = load(build_script)
    try:
        asked, results, said = asked_of(review, *found)
        design = build.caller("the review's data")("api_make_design", asked)
    except (SystemExit, KeyError, ValueError, TypeError) as error:  # the app refused the runs, and said why
        return None, f"{REFUSED}: {error}"
    return pack(build._campaign(str(review["title"]), design, results), site), said


def main(argv: list[str]) -> int:
    """Print the link for one review."""
    if len(argv) not in (2, 3):
        print(__doc__)
        return 1
    review = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    lines = Path(argv[1]).read_text(encoding="utf-8").splitlines()
    repository = Path(argv[2]) if len(argv) == 3 else REPOSITORY
    made, said = link(review, [json.loads(line) for line in lines if line.strip()], repository)
    print(made or said)
    return 0 if made else 2
