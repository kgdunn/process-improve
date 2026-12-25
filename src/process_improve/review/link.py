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
import math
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
#: The fraction of the range between two levels by which a setting may miss a level and still be at it.
SLACK = 0.02
#: How far outside the document's range a setting may lie and be the document's still, as a fraction of the range.
NEAR = 0.25
#: What a link says of the factors whose units the review's record does not settle, by :func:`scale_of`'s answer.
UNSURE = {"worked out": "units worked out", "unknown": "units not known"}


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
    """Return the fit to open: the analyze_experiment call the most claims cite, else the last one of the most runs."""
    fits = [c for c in calls if c["tool"] == "analyze_experiment" and c["input"].get("response_column")]
    fits = [c for c in fits if c["input"].get("design_matrix") and c.get("outcome", "ok") == "ok"]
    cited = Counter(c["recomputed"]["call"] for c in review["claims"] if c.get("recomputed"))
    return max(fits, key=lambda c: (cited[c["id"]], len(c["input"]["design_matrix"]), calls.index(c)), default=None)


def number(text: object) -> float | None:
    """Read a level the review wrote as text; None when it is a label."""
    try:
        return float(text)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def levels_of(read: dict[str, Any] | None) -> tuple[float | None, float | None]:
    """Return a factor's low and high level as numbers, also where the review wrote the units with them."""
    if read is None:
        return None, None
    low, high = (number(str(read[end]).removesuffix(read.get("units") or "")) for end in ("low", "high"))
    return low, high


def on_scale(values: list[float], first: float, last: float) -> bool:
    """Whether settings are a design's on a scale whose two levels are ``first`` and ``last``.

    They hold both levels, and lie between them; or go beyond them, as axial runs do, at one distance on either side.
    """
    low, high = sorted((first, last))
    slack = SLACK * (high - low)
    if not all(min(abs(v - level) for v in values) <= slack for level in (low, high)):
        return False
    beyond = [v for v in values if not low - slack <= v <= high + slack]
    middle = (low + high) / 2
    distances = [abs(v - middle) for v in beyond]
    return not beyond or (min(beyond) < middle < max(beyond) and max(distances) - min(distances) <= 2 * slack)


def in_range(values: list[float], low: float, high: float) -> bool:
    """Whether settings are the document's for lying in its range, though they do not hold both of its levels.

    Runs can be set aside, or miss their target, so a setting may lie outside by ``NEAR`` of the range. Settings that
    a code gives too are not the document's for that: -1 and +1, or levels numbered from -1, 0 or 1. Nor are those
    less than ``NEAR`` of the range's larger end in size, as when a call holds grams for the document's milligrams.
    """
    slack = NEAR * (high - low)
    numbered = min(values) in (-1, 0, 1) and max(values) <= len(set(values))
    size = max(map(abs, values)) >= NEAR * max(abs(low), abs(high))
    inside = low - slack <= min(values) and max(values) <= high + slack
    return inside and size and not numbered and not {-1, 1} <= set(values)


def coding_is_settled(values: list[float], low: float, high: float, listed: list[float]) -> bool:
    """Whether the record leaves only one reading of settings that hold -1 and +1: that they are coded.

    It does not when they can be the document's own (its range holds -1 and +1) or their logarithm, when they go to
    other levels than -1, 0 and +1 (the two levels read can be those of the axial runs), or when the settings they
    stand for are not among those the document lists.
    """
    if low > high or (low <= -1 and high >= 1) or (low > 0 and on_scale([math.log10(low), math.log10(high)], -1, 1)):
        return False
    if not all(min(abs(v - level) for level in (-1, 0, 1)) <= 2 * SLACK for v in values):
        return False
    if not listed or set(values) >= set(listed):  # the document lists nothing, or lists the coded settings
        return True
    stands_for = [(low + high) / 2 + v * (high - low) / 2 for v in values]
    return all(min(abs(v - level) for level in listed) <= 2 * SLACK * (high - low) for v in stands_for)


def scale_of(values: list[Any], read: dict[str, Any] | None, listed: list[float] | None = None) -> str:
    """Say what scale a column's settings are on: a key of ``UNSURE``, or "own", "coded" or "labels".

    The record of a call does not say, so this rests on the levels the review read, and on the settings ``listed`` in
    the tables of the document. "own" is the document's units, "coded" is -1, 0 and +1. "worked out" is a column that
    holds the coded levels where another reading is possible too (:func:`coding_is_settled`); a column on neither
    scale, such as levels numbered 1 and 2, is "unknown".

    shortcut: a fit of the cube's runs only, where the review read the levels of the axial runs, is taken for coded at
    those levels; the record would have to hold the axial distance.
    """
    if not all(isinstance(v, int | float) and not isinstance(v, bool) for v in values):
        return "labels"
    low, high = levels_of(read)
    if low is None or high is None:
        return "labels" if read and {-1, 1} >= set(values) else "unknown"
    own, coded = on_scale(values, low, high), on_scale(values, -1, 1) and low != high
    if own and (not coded or (low, high) == (-1, 1)):
        return "own"
    if coded and not own:
        return "coded" if coding_is_settled(values, low, high, listed or []) else "worked out"
    return "own" if not coded and in_range(values, *sorted((low, high))) else "unknown"


def app_name(text: str) -> str:
    """Return a name the app takes: one that can name a column."""
    return re.sub(r"\W+", "_", text).strip("_")


def factor_of(column: str, values: list[Any], read: dict[str, Any] | None) -> tuple[dict[str, Any], list[Any]]:
    """Return the app's factor for one column of the runs, and its settings in the factor's own units.

    ``read`` is the factor as the review read it. A coded column is put back in its units, its axial runs beyond -1
    and +1 too. A column whose scale is unknown (:func:`scale_of`) keeps its settings, and is given no units.
    """
    name, units = (read["name"], read.get("units") or "") if read else (column, "")
    name = app_name(name) or "factor"
    scale = scale_of(values, read)
    if scale == "labels":
        if read and {-1, 1} >= set(values):  # a coded column of a factor with two labels
            values = [read["low"] if v < 0 else read["high"] for v in values]
        return {"name": name, "type": "categorical", "levels": list(dict.fromkeys(values)), "units": ""}, values
    low, high = levels_of(read)
    if scale in ("coded", "worked out") and low is not None and high is not None:
        values = [(low + high) / 2 + v * (high - low) / 2 for v in values]
    units = "" if scale == "unknown" else units
    return {"name": name, "low": min(values), "high": max(values), "units": units}, values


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


def by_column(factors_read: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return the factors the review read by the column of each, named as a call's table names it."""
    return {app_name(f.get("column") or f["name"]): f for f in factors_read}


def columns_of(rows: list[dict[str, Any]], response: str | None) -> tuple[list[str], str | None]:
    """Return the columns of the runs that are factors, and the one that holds the blocks."""
    columns = [k for k in rows[0] if k != response and k not in NOT_FACTORS]
    block = next((k for k in columns if k.lower() in BLOCK_NAMES), None)
    return [k for k in columns if k != block], block


def listed_in(datasets: list[dict[str, Any]], factor: dict[str, Any] | None) -> list[float]:
    """Return the settings of a factor that the document's tables hold, as the review read them."""
    if factor is None:
        return []
    names = {app_name(factor["name"]), app_name(factor.get("column") or factor["name"])}
    cells = [
        row[at]
        for table in datasets
        for at, column in enumerate(table["columns"])
        if app_name(column) in names
        for row in table["rows"]
        if at < len(row)
    ]
    return [setting for setting in map(number, cells) if setting is not None]


def units_said(rows: list[dict[str, Any]], response: str | None, reading: dict[str, Any]) -> str:
    """Name the factors whose units the review's record does not settle, for the words of the link; "" for none."""
    read = by_column(reading["factors"])
    found: dict[str, list[str]] = {}
    for column in columns_of(rows, response)[0]:
        factor = read.get(app_name(column))
        scale = scale_of([row[column] for row in rows], factor, listed_in(reading.get("datasets") or [], factor))
        found.setdefault(scale, []).append(factor["name"] if factor else column)
    told = [f"{words}: {', '.join(found[scale])}" for scale, words in UNSURE.items() if scale in found]
    return f" ({'; '.join(told)})" if told else ""


def given_design(
    rows: list[dict[str, Any]], response: str | None, factors_read: list[dict[str, Any]], named: str = "response"
) -> dict[str, Any]:
    """Describe the runs to the app: each factor with the name and units the review read, and the blocks.

    ``response`` is the column of the results, which is no factor; ``named`` is what the app calls the response.
    """
    read = by_column(factors_read)
    columns, block = columns_of(rows, response)
    made = [factor_of(k, [row[k] for row in rows], read.get(app_name(k))) for k in columns]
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
    What the link says names each factor whose units had to be worked out, or could not be.
    """
    named = response or next((r["name"] for r in review["reading"]["responses"]), "response")
    asked = given_design(rows, response, review["reading"]["factors"], named)
    results = [row[response] for row in rows] if response else [None] * len(rows)
    said = f"{len(rows)} runs" if response else f"{len(rows)} planned runs"
    return asked, results, said + units_said(rows, response, review["reading"])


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
