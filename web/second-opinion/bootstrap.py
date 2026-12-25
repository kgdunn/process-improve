"""Python glue between the review page and the reviewer's checks.

Pyodide loads this file into the page's worker (``web/second-opinion/worker.js``). The page calls the
``api_*`` functions at the bottom; each takes and returns a JSON string, so only plain text crosses
into JavaScript. ``api_call`` runs one tool of the process-improve registry and returns its line of
the trace; ``api_report`` checks a review against the lines made here and draws its page.

A reader's own report is reviewed by a language model on the site's server, which has no tools
(``deploy/factorial/review_relay.py``): it asks, and this file answers. ``api_read`` takes the text
out of the reader's file, here, so the file itself never leaves the device. ``api_answer`` answers
one of the model's three calls with what the reviewer's command of the same name prints. ``api_study``
makes the study that the review's link opens in Factorial.

A table of runs needs no language model: fixed rules review it (``process_improve.review.rules``).
``api_table`` reads the table a reader pasted or chose and guesses what each column is, ``api_rules_plan``
lists the calls the rules need, and ``api_rules_review`` writes the review from what those calls gave.

The recorder, the checker, the script builder and the page are the package's own reviewer
(``process_improve.review``), which the wheel carries: a review is checked in the browser by the code
that checks it anywhere else.

Security
--------
A review and its calls can come from a language model that read a document nobody vetted. A call's
id and input are checked before the tool runs; the tools validate their own inputs; a review is drawn
only when it passes the checker; every text is escaped where the page is written; and the only link
the page takes is one into Factorial itself. A report is the reader's own file, read in the reader's
own tab: what it could do at worst is stop that tab, so its size is checked and its text is counted
as it is read, and no more is asked of it.
"""

from __future__ import annotations

import base64
import importlib
import io
import json
import logging
import math
import pkgutil
import re
import sys
import time
import zipfile
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

from process_improve._extras import _MissingExtra
from process_improve.review import calls as recorder
from process_improve.review import link as review_link
from process_improve.review import render, reproduce, rules
from process_improve.review.schema import Review, checked, rating

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from types import ModuleType

    Lines = Iterator[tuple[str, str]]  # a report's lines, each with what it is (``PARAGRAPH`` and the others)

#: The only link a report takes: a study packed after the ``#`` of the app's own address.
STUDY_LINK = "https://factori.al/#c="

#: The most calls one review makes here, and the most text the page sends with one request: a report of
#: :data:`MAX_FILE` bytes, written as base64.
MAX_CALLS = 200
MAX_REQUEST = 16 * 2**20

#: The kind of report a file is, by the end of its name: what reads it here, and what the relay is told.
KINDS = {".docx": "docx", ".pdf": "pdf", ".xlsx": "xlsx", ".txt": "text", ".md": "text", ".csv": "text"}
#: What a reader is told a file of each kind is.
WHAT = {"docx": "a Word document", "pdf": "a PDF", "xlsx": "an Excel workbook", "text": "plain text"}
#: The largest file read, and the most one part of a Word document may unpack to, in bytes.
MAX_FILE = 10 * 2**20
MAX_UNPACKED = 64 * 2**20
#: The most characters a report may hold, unless the page gives the relay's own limit; and the fewest: a file
#: with less text than that is a scan, or holds only pictures.
CHARACTERS = 200_000
FEWEST = 200
#: The packages start-up leaves out: what a report is read with, and what a tool draws a chart with. A call that
#: lacks one says so in place of its answer, and the worker installs it and asks again (``answer`` in
#: ``web/python-boot.js``).
ON_DEMAND = ("openpyxl", "pypdf", "plotly")
#: How a call's line of the trace says that a tool stopped for want of a module: in Python's own words, or in
#: the library's (``_extras.require_extra``).
_ABSENT = re.compile(r"(?:ModuleNotFoundError: No module named|ImportError: process_improve needs) '(\w+)")
#: What the library's modules import from plotly, by the name each holds it under. A module that was imported
#: before plotly was installed holds a stand-in under that name (``_extras._MissingExtra``).
FROM_PLOTLY = {
    "go": "plotly.graph_objects",
    "pio": "plotly.io",
    "make_subplots": "plotly.subplots.make_subplots",
    "plotoffline": "plotly.offline.plot",
}
#: The most of one answer that the language model is given. The trace keeps the whole of it.
SAID_MOST = 60_000

#: What the table says each tool does, in seven to ten words. A tool with no line here is described by the first
#: ten words of its own description.
ABOUT = {
    "accelerated_life_test_plan": "Chooses or evaluates the plan of an accelerated life test",
    "analyze_experiment": "Fits a model to the runs and tests its terms",
    "analyze_go_ssd": "Analyzes a group-orthogonal supersaturated design: groups, then factors",
    "analyze_life_test": "Fits failure times of a life test, censored units included",
    "analyze_omars": "Analyzes a definitive screening or OMARS design in stages",
    "augment_design": "Adds runs to a design that was already run",
    "boxplot": "Draws boxplots of numeric columns, one box per group",
    "combination_coverage": "Measures which combinations of factor levels the runs hold",
    "compare_designs": "Scores several designs side by side for one model",
    "confidence_interval": "Gives a confidence interval for the center of values",
    "control_chart": "Builds a control chart and marks points beyond limits",
    "correct_batch_midcourse": "Corrects simulated bioreactor batches mid-course and compares final quality",
    "covering_array": "Builds few runs that hold every combination of levels",
    "create_factorial_design": "Creates a two-level full factorial design in coded units",
    "create_simulator": "Creates a hidden process simulator to practice experiments on",
    "decompose_batch_quality_variance": "Splits batch-to-batch quality variance into its separate sources",
    "detect_multivariate_outliers": "Finds unusual rows using PCA, by SPE and Hotelling's T²",
    "detect_outliers": "Finds outliers in a list with the ESD test",
    "doe_knowledge": "Looks up design-of-experiments knowledge: design types, rules and terms",
    "evaluate_batch_control_policy": "Compares batch operating policies over a simulated bioreactor campaign",
    "evaluate_design": "Scores a design: efficiency, aliasing, power and degrees of freedom",
    "extract_batch_features": "Summarizes each batch's time series as a few features",
    "find_elbow": "Finds the elbow where a curve turns steep to flat",
    "fit_gaussian_process": "Fits a Gaussian process that passes through every run",
    "fit_linear_model": "Fits a linear model from a formula you write",
    "fit_nonlinear": "Fits a nonlinear model by least squares, with standard errors",
    "fit_pca": "Fits a principal component model to a numeric table",
    "fit_pls": "Fits a PLS regression model linking X to Y",
    "generate_design": "Generates a design: factorial, fractional, response surface, optimal or mixture",
    "interaction_components": "Splits three-level interactions into orthogonal two-degree-of-freedom components",
    "median_absolute_deviation": "Computes the median absolute deviation, a robust spread measure",
    "multistratum_anova": "Analyzes variance of designs run in groups, such as split-plots",
    "mva_explain": "Explains why some rows sit apart in a multivariate model",
    "mva_fit": "Adds a PCA or PLS model to a session",
    "mva_open": "Opens a multivariate analysis session on a data table",
    "mva_predict": "Projects rows through a model of a multivariate session",
    "mva_script": "Writes the Python code that rebuilds a session's multivariate models",
    "nonlinear_design": "Designs runs for a nonlinear model from guessed parameters",
    "normality_test": "Tests whether values are consistent with a normal distribution",
    "open_in_factorial": "Returns a link that opens the planned study in Factorial",
    "optimize_responses": "Finds factor settings that best meet the response goals",
    "pca_predict": "Projects new observations into a fitted PCA model",
    "pls_predict": "Predicts Y for new observations from a fitted PLS model",
    "process_capability": "Computes the capability index Cpk against the specification limits",
    "query_concept_graph": "Queries the textbook's graph of design terms, in Cypher",
    "read_run_sheet": "Reads a filled run sheet back into runs and results",
    "recommend_next_step": "Decides the next round of experiments from results so far",
    "recommend_strategy": "Recommends a staged experimental strategy for a described problem",
    "repeated_median": "Computes the repeated median slope, a robust slope estimate",
    "reveal_simulator": "Reveals the hidden model behind a practice simulator",
    "robust_regression": "Fits a straight line that resists outliers in the data",
    "robust_scale_sn": "Computes the Sn estimate, a robust measure of spread",
    "robust_summary_stats": "Summarizes values with classical and robust statistics side by side",
    "scale_data": "Centers each column and scales it to unit variance",
    "search_design_catalog": "Searches the catalog of designs printed in books and papers",
    "select_analysis_recipe": "Matches a request to a predefined step-by-step analysis recipe",
    "sensory_analyze_descriptive": "Runs the descriptive sensory panel analysis from start to finish",
    "sensory_panel_check": "Assesses how well each panelist of a sensory panel performs",
    "sensory_reshape_to_long": "Reshapes sensory panel data into one row per rating",
    "sensory_validate_descriptive": "Checks descriptive sensory panel data against the expected layout",
    "simulate_batch_campaign": "Simulates a campaign of bioreactor batches under one policy",
    "simulate_design_performance": "Simulates how well designs recover an expected process model",
    "simulate_process": "Runs a practice simulator at the factor settings given",
    "suggest_next_runs": "Proposes the next runs from a model of all runs",
    "trade_off_table": "Shows which two-level designs fit each budget of runs",
    "ttest_paired_samples": "Tests whether paired measurements differ on average, pair by pair",
    "ttest_two_samples": "Tests whether the means of two independent groups differ",
    "variance_components": "Estimates how much each grouping contributes to the spread",
    "visualize_doe": "Draws a chart of a design or a fitted model",
    "within_between_variance": "Splits variability into its within-group and between-group parts",
    "write_run_sheet": "Writes the runs as a run sheet to fill in",
    "yates_table": "Computes effects of a full factorial by Yates's algorithm",
}


# ---------------------------------------------------------------------------
# Plain JSON
# ---------------------------------------------------------------------------


def _clean(value: object) -> object:
    """Return ``value`` as JSON can hold it: NaN and infinity as null, anything that is not JSON as its text."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value if value is None or isinstance(value, str | int | bool) else str(value)


def _request(payload: str) -> dict:
    """Return the page's request, read from its JSON."""
    if len(payload) > MAX_REQUEST:
        raise ValueError("The request is larger than the page sends.")
    request = json.loads(payload or "{}")
    if not isinstance(request, dict):
        raise TypeError("A request is a JSON object.")
    return request


def _reply(fn: Callable[[dict], dict], payload: str) -> str:
    """Run ``fn`` on the page's request and return its answer, or the reason it was refused, as JSON."""
    try:
        return json.dumps({"ok": True, **fn(_request(payload))}, allow_nan=False)
    except ModuleNotFoundError as error:
        package = (error.name or "").partition(".")[0]
        if package not in ON_DEMAND:
            raise
        return json.dumps({"needs": package})
    except (KeyError, TypeError, ValueError) as error:
        return json.dumps({"ok": False, "error": str(error)})


def installed(modules: str) -> None:
    """Take the worker's word that packages of :data:`ON_DEMAND` are in (``provider`` in ``web/python-boot.js``).

    A package is imported by the call that needs it, which the worker makes again. The library's own modules are
    the exception: each tried plotly once, when start-up imported it, and holds a stand-in for it since. With
    plotly in, each stand-in gives way to what the module wanted (:data:`FROM_PLOTLY`).
    """
    if "plotly" not in json.loads(modules):
        return
    for name, module in list(sys.modules.items()):
        if name.startswith("process_improve."):
            for held, wanted in FROM_PLOTLY.items():
                if isinstance(vars(module).get(held), _MissingExtra):
                    setattr(module, held, pkgutil.resolve_name(wanted))


# ---------------------------------------------------------------------------
# A reader's report: the text of a Word document, a PDF or an Excel workbook
# ---------------------------------------------------------------------------


class _RefusedError(ValueError):
    """A report that is read, and cannot be reviewed: the reason, in words for its reader."""


_WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_MATH = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
_BOTH = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
_TEXT = {f"{_WORD}t", f"{_MATH}t"}
_BREAKS = {f"{_WORD}tab": "\t", f"{_WORD}br": "\n", f"{_WORD}cr": "\n", f"{_WORD}noBreakHyphen": "-"}
#: The sign of a piece of a line that is set higher or lower than the rest, and of a fraction; "" of plain text.
RAISED, LOWERED, FRACTION = "^", "_", "/"
_SET = {"superscript": RAISED, "subscript": LOWERED}
#: What is written after ^ or _ with no parentheses, and what a fraction holds with none.
_PLAIN = re.compile(r"[-+−]?\w+(?:\.\w+)?|[*†‡′″]+")  # noqa: RUF001 - a typeset minus sign
_OPERAND = re.compile(r"[\w.^]+")
_ORDINAL = {"st", "nd", "rd", "th"}
_SPACES = re.compile(r" {3,}")
_HEADING = re.compile(r"heading ([1-6])")
#: What a line of a report is, in one character. A reader of a file gives it with each line, and the page draws
#: the report by it (``shaped`` in ``web/second-opinion/own.js``); the text that is reviewed holds no sign of it. A
#: heading is its level, 1 to 6. The others: a paragraph, an item of a list, a row of a table (a bar between its
#: cells), a row of a sheet (a tab between its cells), a mark of where a page or a sheet starts, a line of a page as
#: it was set, and a blank line.
PARAGRAPH, ITEM, ROW, CELLS, MARK, SET, BLANK = "p", "i", "r", "c", "m", "s", " "


def _levels(archive: zipfile.ZipFile) -> dict[str, str]:
    """Return the level of each heading style of a Word document, and the sign of each raised or lowered one, by its id.

    A style's id follows the language Word was set to, and its name does not: it is "heading 1" in every one.
    """
    try:
        holds = archive.getinfo("word/styles.xml")
    except KeyError:
        return {}
    if holds.file_size > MAX_UNPACKED:
        return {}
    try:
        styles = ET.fromstring(archive.read(holds))  # noqa: S314 - as the document itself
    except (ET.ParseError, zipfile.BadZipFile):  # the text is read all the same: its headings as paragraphs
        return {}
    levels = {}
    for style in styles.iter(f"{_WORD}style"):
        name = style.find(f"{_WORD}name")
        said = "" if name is None else name.get(f"{_WORD}val", "").lower()
        if level := "1" if said == "title" else (_HEADING.fullmatch(said) or [None, None])[1]:
            levels[style.get(f"{_WORD}styleId")] = level
        elif style.get(f"{_WORD}type") == "character" and (sign := _sign(style, {})):
            levels[style.get(f"{_WORD}styleId")] = sign
    return levels


def _set(node: ET.Element, path: str, space: str, default: str = "") -> str:
    """Return the value that a property of a Word element has, or the one it has when it is not given."""
    found = node.find("/".join(f"{space}{name}" for name in path.split("/")))
    return default if found is None else found.get(f"{space}val", default)


def _sign(run: ET.Element, levels: dict[str, str]) -> str:
    """Return how a run of text is set: raised, lowered, or "" on the line."""
    given = _set(run, "rPr/vertAlign", _WORD)
    sign = _SET.get(given, "") if given else levels.get(_set(run, "rPr/rStyle", _WORD), "")
    return sign if sign in _SET.values() else ""


def _whole(text: str) -> bool:
    """Whether a text is one pair of parentheses with what they hold."""
    depth = 0
    for at, character in enumerate(text):
        depth += (character == "(") - (character == ")")
        if not depth:
            return at == len(text) - 1 and text[0] == "("
    return False


def _grouped(text: str) -> str:
    return text if _whole(text) else f"({text})"


def _joined(pieces: Iterable[tuple[str, str]]) -> str:
    """Write the pieces of a line one after the other, so that no number reads as another.

    What is raised follows a ^ and what is lowered a _, as 10^-3, 2^(6-2) and x_1; it takes parentheses when it is
    more than one number or word, or when a letter or a digit follows it. A fraction is 12/4, and (3/8) beside a number.
    """
    merged: list[list[str]] = []
    for sign, text in pieces:
        if text and merged and merged[-1][0] == sign != FRACTION:  # Word splits a text into runs where it likes
            merged[-1][1] += text
        elif text:
            merged.append([sign, text])
    line = ""
    for at, (sign, text) in enumerate(merged):
        follows = merged[at + 1] if at + 1 < len(merged) else ["", ""]
        touches = follows[0] == FRACTION or (not follows[0] and re.match(r"\.?\w|\(", follows[1]) is not None)
        inner = text.strip()
        if not sign or not inner or (sign == RAISED and inner in _ORDINAL and line[-1:].isdigit()):
            line += text
        elif sign == FRACTION:
            line += f"({text})" if touches or re.search(r"[\w.)]$", line) else text
        else:
            before, after = text[: len(text) - len(text.lstrip())], text[len(text.rstrip()) :]
            plain = _PLAIN.fullmatch(inner) and not (touches and not after)
            line += f"{before}{sign}{inner if plain else _grouped(inner)}{after}"
    return line


def _pieces(node: ET.Element, levels: dict[str, str]) -> Iterator[tuple[str, str]]:
    """Yield the text of a Word paragraph in pieces, each with how it is set: a sign of :data:`_SET`, or a fraction."""
    for part in node:
        if part.tag in _TEXT:
            yield "", part.text or ""
        elif part.tag in _BREAKS:
            yield "", _BREAKS[part.tag]
        elif part.tag == f"{_WORD}r":
            yield _sign(part, levels), _joined(_pieces(part, levels))
        elif part.tag == f"{_WORD}p":  # a paragraph of a text box, which stands in the paragraph it is tied to
            yield "", "\n"
            yield "", _joined(_pieces(part, levels))
            yield "", "\n"
        elif part.tag == f"{_BOTH}AlternateContent":  # one thing in two forms, for a new Word and an old one
            forms = [_joined(_pieces(form, levels)) for form in part]
            yield "", next((form for form in forms if form.strip()), "")
        elif layout := LAYOUTS.get(part.tag.removeprefix(_MATH)) if part.tag.startswith(_MATH) else None:
            yield from layout(_Layout(part, levels))
        else:
            yield from _pieces(part, levels)


class _Layout:
    """A part of a Word equation, whose layout says what its parts are to one another."""

    def __init__(self, part: ET.Element, levels: dict[str, str]) -> None:
        self.part, self.levels = part, levels

    def __getitem__(self, name: str) -> str:
        """Return the text of one of its parts: ``num`` of a fraction, ``e`` of what stands on the line."""
        found = self.part.find(f"{_MATH}{name}")
        return "" if found is None else _joined(_pieces(found, self.levels)).strip()

    def each(self, name: str) -> list[str]:
        """Return the text of each of several parts, such as the rows of a matrix."""
        return [_joined(_pieces(found, self.levels)).strip() for found in self.part.findall(f"{_MATH}{name}")]

    def has(self, path: str, default: str = "") -> str:
        return _set(self.part, path, _MATH, default)

    @property
    def base(self) -> str:
        """What an exponent or an index stands on: a fraction there is one thing."""
        return _grouped(self["e"]) if "/" in self["e"] else self["e"]


def _over(it: _Layout) -> list[tuple[str, str]]:
    above, below = it["num"], it["den"]
    if it.has("fPr/type") == "noBar":
        return [("", f"({above} over {below})")]
    return [(FRACTION, "/".join(x if _OPERAND.fullmatch(x) else _grouped(x) for x in (above, below)))]


def _root(it: _Layout) -> list[tuple[str, str]]:
    inside, degree = _grouped(it["e"]), it["deg"]
    return [("", inside), (RAISED, f"1/{degree}")] if degree else [("", f"√{inside}")]


def _bracketed(it: _Layout) -> list[tuple[str, str]]:
    held = it.has("dPr/sepChr", "|").join(it.each("e"))
    return [("", it.has("dPr/begChr", "(") + held + it.has("dPr/endChr", ")"))]


def _summed(it: _Layout) -> list[tuple[str, str]]:
    return [("", it.has("naryPr/chr", "∫")), (LOWERED, it["sub"]), (RAISED, it["sup"]), ("", f" {it['e']}")]


def _tabled(it: _Layout) -> list[tuple[str, str]]:
    rows = [" ".join(_Layout(row, it.levels).each("e")) for row in it.part.findall(f"{_MATH}mr")]
    return [("", f"[{'; '.join(rows)}]")]


#: How each layout of a Word equation is written on a line, by its element. Any other only frames what it holds.
LAYOUTS: dict[str, Callable[[_Layout], list[tuple[str, str]]]] = {
    "f": _over,
    "rad": _root,
    "d": _bracketed,
    "nary": _summed,
    "m": _tabled,
    "sSup": lambda it: [("", it.base), (RAISED, it["sup"])],
    "sSub": lambda it: [("", it.base), (LOWERED, it["sub"])],
    "sSubSup": lambda it: [("", it.base), (LOWERED, it["sub"]), (RAISED, it["sup"])],
    "sPre": lambda it: [(LOWERED, it["sub"]), (RAISED, it["sup"]), ("", it["e"])],
    "limLow": lambda it: [("", it.base), (LOWERED, it["lim"])],
    "limUpp": lambda it: [("", it.base), (RAISED, it["lim"])],
    "func": lambda it: [("", it["fName"] + _grouped(it["e"]))],
    "acc": lambda it: [("", it["e"] + it.has("accPr/chr", "\u0302"))],  # a hat, over the last letter
    "bar": lambda it: [("", it["e"] + ("\u0304" if it.has("barPr/pos") == "top" else ""))],
    "eqArr": lambda it: [("", "; ".join(it.each("e")))],
}


def _blocks(node: ET.Element, levels: dict[str, str]) -> Lines:
    """Yield a Word document's paragraphs in order, and each row of a table as one line, a bar between its cells."""
    for part in node:
        if part.tag == f"{_WORD}p":
            style = part.find(f"{_WORD}pPr/{_WORD}pStyle")
            heading = None if style is None else levels.get(style.get(f"{_WORD}val"))
            listed = part.find(f"{_WORD}pPr/{_WORD}numPr") is not None
            yield heading or (ITEM if listed else PARAGRAPH), _joined(_pieces(part, levels))
        elif part.tag == f"{_WORD}tr":
            # A row is one line, so a line break inside a cell is a space: it would end the row in the text sent.
            cells = (" ".join(text for _, text in _blocks(cell, levels)) for cell in part.findall(f"{_WORD}tc"))
            yield ROW, " | ".join(" ".join(filter(None, (bit.strip() for bit in cell.splitlines()))) for cell in cells)
        else:
            yield from _blocks(part, levels)


def _docx(raw: bytes) -> Lines:
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        holds = archive.getinfo("word/document.xml")
        if holds.file_size > MAX_UNPACKED:
            raise _RefusedError(f"The document unpacks to more than {MAX_UNPACKED // 2**20} MB, which is not read.")
        body = ET.fromstring(archive.read(holds))  # noqa: S314 - the reader's own file, in their own tab
        levels = _levels(archive)
    yield from _blocks(body, levels)


def _cell(value: object) -> str:
    """Return a cell of a workbook as a reader sees it: nothing for an empty one, and a number without its noise."""
    if value is None:
        return ""
    return f"{value:.10g}" if isinstance(value, float) else str(value)


def _xlsx(raw: bytes) -> Lines:
    openpyxl = importlib.import_module("openpyxl")
    book = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, data_only=True)  # a formula's last value
    for sheet in book.worksheets:
        yield MARK, f"[sheet {sheet.title}]"
        for row in sheet.iter_rows(values_only=True):
            if line := "\t".join(map(_cell, row)).rstrip("\t"):
                yield CELLS, line


def _pdf(raw: bytes) -> Lines:
    pypdf = importlib.import_module("pypdf")
    logging.getLogger("pypdf").setLevel(logging.ERROR)  # it warns of each line of text set at an angle, page by page
    reader = pypdf.PdfReader(io.BytesIO(raw))
    if reader.is_encrypted:
        try:
            opened = reader.decrypt("")  # many a PDF is locked against printing alone, and opens with no password
        except Exception:  # noqa: BLE001 - a lock pypdf cannot open here, whatever it says of it
            opened = 0
        if not opened:
            raise _RefusedError("The PDF is locked with a password. Save a copy without one, and choose that.")
    for number, page in enumerate(reader.pages, start=1):
        yield MARK, f"[page {number}]"
        yield SET, page.extract_text(extraction_mode="layout") or ""  # a table's columns stay in their rows


def _plain(raw: bytes) -> Lines:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:  # a file saved by a spreadsheet before UTF-8 was its default
        text = raw.decode("cp1252", errors="replace")
    yield PARAGRAPH, text


READERS: dict[str, Callable[[bytes], Lines]] = {"docx": _docx, "pdf": _pdf, "xlsx": _xlsx, "text": _plain}


def _tidy(parts: Iterable[tuple[str, str]]) -> Lines:
    """Yield a report's lines without the padding its layout leaves: a run of spaces as two, a blank line once."""
    blank = True  # so that no report starts with one
    for kind, part in parts:
        for line in part.splitlines() or [""]:
            tidy = _SPACES.sub("  ", line).strip(" ")
            if tidy or not blank:
                yield (kind if tidy else BLANK), tidy
            blank = not tidy


def _within(lines: Iterable[tuple[str, str]], most: int) -> tuple[str, str]:
    """Join a report's lines, and what each is, and stop at a line that holds more than a review reads."""
    kinds, kept, size = [], [], 0
    for kind, line in lines:
        size += len(line) + 1
        if size > most:
            reason = f"The report holds more than {most:,} characters, the most a review reads."
            raise _RefusedError(f"{reason} Choose a file with only the pages about the experiment.")
        kinds.append(kind)
        kept.append(line)
    return "\n".join(kept), "".join(kinds)


def _read(request: dict) -> dict:
    name, data, most = request["name"], request["data"], request.get("most", CHARACTERS)
    if not isinstance(name, str) or not isinstance(data, str):
        raise TypeError("A report is a file's name, and its bytes as base64.")
    if not isinstance(most, int) or isinstance(most, bool) or most < FEWEST:
        raise TypeError("The most characters a report may hold is a whole number.")
    kind = KINDS.get(name[name.rfind(".") :].lower())
    if kind is None:
        raise ValueError("A report is a Word document (.docx), a PDF or an Excel workbook (.xlsx).")
    raw = base64.b64decode(data, validate=True)
    if len(raw) > MAX_FILE:
        raise ValueError(f"A report is a file of at most {MAX_FILE // 2**20} MB.")
    try:
        read, shape = _within(_tidy(READERS[kind](raw)), most)
    except (ModuleNotFoundError, _RefusedError):  # the worker installs what reads it; or the reader is told why
        raise
    except Exception as error:  # a file nobody vetted can stop its reader in any way
        reason = f"{type(error).__name__}: {error}"[:200]
        raise ValueError(f"The file could not be read as {WHAT[kind]} ({reason}).") from error
    text = read.encode("utf-8", errors="replace").decode("utf-8").replace("\x00", "").strip()
    if len("".join(text.split())) < FEWEST:
        reason = "A scanned report is a picture of its words, which a review cannot read."
        raise ValueError(f"Almost no text was found in the file. {reason}")
    # The text lost the white space at its two ends, and with it any line that held nothing else: so did the shape.
    first = read[: len(read) - len(read.lstrip())].count("\n")
    return {"kind": kind, "text": text, "characters": len(text), "shape": shape[first:][: text.count("\n") + 1]}


# ---------------------------------------------------------------------------
# What the page asks
# ---------------------------------------------------------------------------


def _tools(_: dict) -> dict:
    specs = sorted(recorder._registry().get_tool_specs(), key=lambda spec: spec["name"])
    first_words = {spec["name"]: " ".join(spec["description"].split()[:10]) for spec in specs}
    return {"tools": [{"name": name, "about": ABOUT.get(name, words)} for name, words in first_words.items()]}


def _call(request: dict) -> dict:
    call_id, tool, tool_input = request["id"], request["tool"], request["input"]
    if not (isinstance(call_id, str) and reproduce.CALL_ID.fullmatch(call_id)):
        raise ValueError("A call's id is T and a number, such as T1.")
    if not isinstance(tool, str) or not isinstance(tool_input, dict):
        raise TypeError("A call names a tool and gives its input as an object.")
    record = recorder.run(tool, tool_input, call_id)
    # A tool that draws a chart imports plotly when it is called, and the recorder writes a tool that raises down
    # as crashed. For want of a package the worker installs, the call is not answered: it is made again with it.
    lacks = _ABSENT.match(str(record["output"].get("error"))) if record["outcome"] == "crashed" else None
    if lacks and lacks[1] in ON_DEMAND:
        raise ModuleNotFoundError(record["output"]["error"], name=lacks[1])
    return {"call": _clean(record)}


def _report(request: dict) -> dict:
    review, calls, link = request["review"], request["calls"], request.get("link")
    if not isinstance(calls, list) or len(calls) > MAX_CALLS:
        raise ValueError(f"A review has at most {MAX_CALLS} calls.")
    if link is not None and not (isinstance(link, str) and link.startswith(STUDY_LINK)):
        raise ValueError("A report links only to a study in Factorial.")
    trace = {call["id"]: call for call in calls}
    opens = (link, str(request.get("said", "runs")))
    html = render.drawn(json.dumps(review), trace, opens, request.get("document"))
    return {
        "html": html,
        "script": reproduce.script(review, calls),
        "rating": rating(Review.model_validate(review)),
        "title": str(review["title"]),
    }


def _said(said: str) -> str:
    """Return an answer as the language model is given it: whole, or its start and a line that says what was cut."""
    if len(said) <= SAID_MOST:
        return said
    return f"{said[:SAID_MOST]}\n[cut: the answer holds {len(said)} characters, and its first {SAID_MOST} are here]"


def _answer(request: dict) -> dict:
    name, given = request["name"], request["input"]
    if not isinstance(given, dict):
        raise TypeError("A call's input is an object.")
    start = time.perf_counter()
    made: dict = {}
    match name:
        case "spec":
            said = recorder.spec(str(given["tool"]))
            outcome = "ok" if said else "invalid"
            said = said or f"no tool is named {given['tool']!r}: the tools are listed in your instructions"
        case "call":
            made = _call({"id": request["id"], "tool": given["tool"], "input": given["input"]})
            outcome, said = made["call"]["outcome"], recorder.printed(made["call"])
        case "check":
            calls = request["calls"]
            if not isinstance(calls, list) or len(calls) > MAX_CALLS:
                raise ValueError(f"A review has at most {MAX_CALLS} calls.")
            passed, said = checked(given["review"], {call["id"]: call for call in calls}, request.get("document"))
            outcome = "passed" if passed else "failed"
        case _:
            raise ValueError("The reviewer has three tools: spec, call and check.")
    record = made.get("call", {})
    result = {
        "output": _said(said),
        "error": outcome not in {"ok", "passed"},
        "outcome": outcome,
        "seconds": record.get("seconds", round(time.perf_counter() - start, 3)),
        "refused_parts": len(record.get("refused_parts", [])),
        "passed": outcome == "passed",
    }
    return {"result": result, **made}


#: The designed-experiments page's own Python (``web/bootstrap.py``), once it is here: it makes a study of runs.
_APP: list[ModuleType] = []


def designs_from(app: ModuleType) -> None:
    """Take the designed-experiments page's own Python, which makes the study a review's link opens.

    The worker loads it when the first review asks for its link (``web/second-opinion/worker.js``). That file refuses to
    import a package it found absent until its own worker says the package is in. Here nothing is installed while
    a call runs, so it is told at once that every one is.
    """
    app.installed(json.dumps(list(app.ON_DEMAND)))
    _APP[:] = [app]


def _study(request: dict) -> dict:
    review, calls = request["review"], request["calls"]
    found = review_link.runs_to_open(review, calls)
    if found is None:
        return {"design": None, "said": review_link.NO_RUNS}
    asked, responses, said = review_link.asked_of(review, *found)
    if not _APP:
        raise ValueError("The designed-experiments page's Python is not here to make the study.")
    reply = json.loads(_APP[0].api_make_design(json.dumps(asked)))
    if not reply.get("ok"):
        return {"design": None, "said": f"{review_link.REFUSED}: {reply.get('error')}"}
    return {"design": reply["result"], "responses": responses, "title": str(review["title"]), "said": said}


# ---------------------------------------------------------------------------
# A table of runs, reviewed by fixed rules: no language model reads anything
# ---------------------------------------------------------------------------

#: What a column of a reader's table can be to the rules; any other role the app's reader guesses is not used.
ROLES = ("factor", "response", "block", "order")


def _app(fn: str, asked: dict) -> dict:
    """Ask the designed-experiments page's own Python, and return its result; its refusal is the refusal here."""
    if not _APP:
        raise ValueError("The designed-experiments page's Python is not here to read the table.")
    reply = json.loads(getattr(_APP[0], fn)(json.dumps(asked)))
    if reply.get("needs"):  # what the worker installs, and then it asks again
        raise ModuleNotFoundError(f"No module named {reply['needs']!r}", name=reply["needs"])
    if not reply.get("ok"):
        raise ValueError(reply.get("error"))
    return reply["result"]


#: Headings of a column that groups the runs, as a block does, in a table with no column headed as its block.
_GROUPS = re.compile(r"(?i)^(day|batch|lot|shift|week|operator)s?$")


def _role(column: dict, set_at: int) -> str:
    """Guess what a column is to the rules, from what the app's reader took it to be. The reader corrects it.

    The app's reader names a response in every table, as a study has one. A table of a plan has none: a response
    at no more settings than a factor is set at (``set_at``) was named for want of one, and is a factor here.
    """
    if column["role"] == "response" and column["settings"] <= set_at:
        return "factor"
    return column["role"] if column["role"] in ROLES else "ignore"


def _table(request: dict) -> dict:
    asked = {key: request[key] for key in ("text", "xlsx_base64", "sheet") if isinstance(request.get(key), str)}
    read = _app("api_read_table", asked)
    # the most settings a factor of this table is set at; a column at more than a few was measured
    factors = [column["settings"] for column in read["columns"] if column["role"] == "factor"]
    set_at = min(max(factors, default=0), _APP[0].FEW_SETTINGS)
    columns = [
        {
            "name": column["label"] or column["heading"],
            "units": column["units"],
            "role": _role(column, set_at),
            "kind": column["kind"],
            "settings": column["settings"],
            "read_as": column["read_as"],
        }
        for column in read["columns"]
    ]
    groups = [column for column in columns if column["role"] == "factor" and _GROUPS.match(column["name"])]
    if groups and not any(column["role"] == "block" for column in columns):
        groups[0]["role"] = "block"
    return {"columns": columns, "rows": read["rows"], "sheets": read["sheets"], "sheet": read["sheet"]}


def _trace(request: dict) -> tuple[dict, dict]:
    """Return the table the reader confirmed and the calls made for it so far, by their ids."""
    table, made = request["table"], request.get("calls", [])
    if not isinstance(table, dict) or not isinstance(made, list) or len(made) > MAX_CALLS:
        raise TypeError(f"A review by rule takes a table, and at most {MAX_CALLS} calls.")
    return table, {call["id"]: call for call in made}


def _report_text(request: dict) -> str:
    """Return the text of the report on the same runs, or none when the reader gave none."""
    report = request.get("report") or ""
    if not isinstance(report, str) or len(report) > CHARACTERS:
        raise TypeError(f"A report is text, of at most {CHARACTERS} characters.")
    return report


def _rules_plan(request: dict) -> dict:
    table, trace = _trace(request)
    return {"calls": rules.plan(rules.read(table), trace, _report_text(request))}


def _rules_review(request: dict) -> dict:
    table, trace = _trace(request)
    report = _report_text(request)
    return {"review": _clean(rules.write(table, trace, report)), "document": rules.document_of(table, report)}


def api_tools(payload: str) -> str:
    """Return every tool the registry holds, with the short line the table shows for it."""
    return _reply(_tools, payload)


def api_call(payload: str) -> str:
    """Run one tool call, ``{id, tool, input}``, and return its line of the trace: how it ended and what it gave."""
    return _reply(_call, payload)


def api_report(payload: str) -> str:
    """Check a review against the calls made here and return its page, its script and its verdict.

    A review that fails a check is refused with what is wrong with it, one line for each fault, and no page is drawn.
    """
    return _reply(_report, payload)


def api_read(payload: str) -> str:
    """Return the text of a reader's report, ``{name, data, most}``: its kind, its text and how long that is.

    ``data`` is the file's bytes as base64, and ``most`` the most characters a review reads. A file that holds
    more, a locked one and one with almost no text are refused with what the reader can do about it.
    """
    return _reply(_read, payload)


def api_answer(payload: str) -> str:
    """Answer one call of the reviewer's three tools, ``{name, input}``, as its command prints.

    ``spec`` gives a tool's inputs. ``call`` runs a tool under the ``id`` given and adds its line of the trace as
    ``call``. ``check`` checks a review against the ``calls`` made here and the ``document`` it quotes. ``result``
    is what the review relay takes for the call: the text for the language model, and how the call ended.
    """
    return _reply(_answer, payload)


def api_study(payload: str) -> str:
    """Return what a link to Factorial opens for a review: the design of its runs, and the result of each.

    The design is made by the app's own Python, so the app opens it as it opens any study. With no table of runs
    in the review, or runs the app does not take, ``design`` is null and ``said`` is the reason.
    """
    return _reply(_study, payload)


def api_table(payload: str) -> str:
    """Read a table of runs, pasted as ``text`` or a workbook as ``xlsx_base64``, and guess what each column is.

    The designed-experiments page's own Python reads it, as it reads a table a reader brings to a study. Each
    column comes back with its ``name``, its ``units`` and a guessed ``role``, which the reader corrects: a
    factor, a response, the block, or ``ignore``.
    """
    return _reply(_table, payload)


def api_rules_plan(payload: str) -> str:
    """List the calls the rules need for a ``table``, each ``{id, tool, input, why}``, given the ``calls`` made so far.

    A ``report`` on the same runs can ask for more, a fit of the terms that a table of it lists. What a call gave can
    ask for one more: a fit with a run far out of line is made again without that run. The
    page asks again after it made the calls, until the list holds no call it has not made.
    """
    return _reply(_rules_plan, payload)


def api_rules_review(payload: str) -> str:
    """Write the review of a ``table`` from the ``calls`` made for it, and return it with the text it quotes.

    ``report`` is the text of a report on the same runs, if the reader gave one: each of its numbers that the
    rules can place is compared with what the calls gave. The ``document`` is the table as text, then the report.
    """
    return _reply(_rules_review, payload)
