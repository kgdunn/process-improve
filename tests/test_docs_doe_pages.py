"""Run the Python examples of the designed-experiments and model-inversion user-guide pages, in page order.

Each page is one script: its ``.. code-block:: python`` blocks run in order in a shared
namespace, as a reader would paste them. A block that raises, or that triggers one of the
library's own deprecation warnings, fails the page, so the documented examples cannot rot.

A page shows an output in one of two places, and each is compared with what was printed there:

- a comment on or directly under a top-level statement that prints, with what the statement prints.
  A remark may follow the output after a comma or a colon (``# 0.6: vanillin is left out``);
- a literal block (``::`` or ``.. code-block:: text``) directly after a Python block, with what the
  statements of that block print that have no such comment.

Runs of white space count as one space, and ``...`` stands for any text. A page on which nothing was
compared fails. A comment on a statement that prints nothing is a remark, and is not compared. Nor is a
literal block that an RST comment parts from its Python block: the comment says why (two blocks of
``split_plot_analysis.rst``, whose design follows from a tie that the last digit of a sum decides).

A Python block directly after a one-line comment that starts with ``_NOT_RUN`` is not run: it uses names the
reader supplies. A page that reads a data set from openmv.net gets the copy bundled with the package.
"""

from __future__ import annotations

import ast
import contextlib
import doctest
import io
import re
import textwrap
import warnings
from pathlib import Path

import matplotlib as mpl
import pandas as pd
import pytest

from tests.test_readme import BUNDLED

mpl.use("Agg")

_PAGES = Path(__file__).resolve().parent.parent / "docs" / "user_guide"
_DIRECTIVE = re.compile(r"^(?P<indent>\s*)\.\. code-block:: python\s*$")
_NOT_RUN = ".. shortcut: tests/test_docs_doe_pages.py does not run this block"


def python_blocks(path: Path) -> list[tuple[int, str]]:
    """Return ``(line number, code)`` for every Python code block in an RST file that is to run."""
    lines = path.read_text(encoding="utf-8").splitlines()
    found, i = [], 0
    while i < len(lines):
        match = _DIRECTIVE.match(lines[i])
        i += 1
        if not match or "".join(lines[max(i - 3, 0) : i - 1]).startswith(_NOT_RUN):
            continue
        indent = len(match["indent"])
        while i < len(lines) and lines[i].lstrip().startswith(":"):  # directive options
            i += 1
        start, body = i, []
        while i < len(lines) and (not lines[i].strip() or len(lines[i]) - len(lines[i].lstrip()) > indent):
            body.append(lines[i])
            i += 1
        found.append((start, textwrap.dedent("\n".join(body))))
    return found


def shown_comment(code: list[str], statement: ast.stmt) -> str:
    """Return the comment on the last line of ``statement`` and on the lines directly under it."""
    last = statement.end_lineno
    lines = [code[last - 1].encode()[statement.end_col_offset :].decode()]
    while last < len(code) and code[last].lstrip().startswith("#"):
        lines.append(code[last])
        last += 1
    return "\n".join(line.strip().removeprefix("#") for line in lines).strip()


def shown_block(lines: list[str], start: int) -> tuple[int, str]:
    """Return ``(line number, text)`` of the literal block directly after the Python block at ``start``."""

    def end(i: int) -> int:
        while i < len(lines) and (not lines[i].strip() or lines[i][0].isspace()):
            i += 1
        return i

    first = end(start)
    if first == len(lines) or not re.match(r"(?!\.\.).*::$|\.\. code-block:: text$", lines[first]):
        return first, ""
    return first + 1, "\n".join(lines[first + 1 : end(first + 1)]).strip()


def same(shown: str, printed: str) -> bool:
    """Whether ``shown`` is ``printed``, or is followed after a comma or a colon by a remark."""
    printed = " ".join(printed.split())
    flags = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE
    shown = " ".join(shown.split())
    return shown.startswith((f"{printed}, ", f"{printed}: ")) or doctest.OutputChecker().check_output(
        shown, printed, flags
    )


@pytest.mark.parametrize(
    "page",
    [
        pytest.param("constrained_designs.rst", marks=pytest.mark.slow),
        "region_limits.rst",
        pytest.param("design_evaluation.rst", marks=pytest.mark.slow),
        pytest.param("screening_and_space_filling.rst", marks=pytest.mark.slow),
        pytest.param("nonlinear_designs.rst", marks=pytest.mark.slow),
        pytest.param("life_test_plans.rst", marks=pytest.mark.slow),
        pytest.param("covering_arrays.rst", marks=pytest.mark.slow),
        "doe_strategy.rst",
        "next_step.rst",
        "split_plot_analysis.rst",
        "model_selection.rst",
        "checking_a_fit.rst",
        "ranking_terms.rst",
        "reading_a_blend.rst",
        "reading_an_optimum.rst",
        pytest.param("omars_designs.rst", marks=pytest.mark.slow),
        "interactions.rst",
        "blocked_models.rst",
        pytest.param("design_catalog.rst", marks=pytest.mark.slow),
        "run_sheets.rst",
        "glm_analysis.rst",
        "ai_assistants.rst",
        "doe_coverage.rst",
        pytest.param("model_inversion.rst", marks=[pytest.mark.slow, pytest.mark.dataset]),
    ],
)
def test_page_examples_run(page: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _PAGES / page
    lines = path.read_text(encoding="utf-8").splitlines()
    blocks = python_blocks(path)
    if page == "doe_coverage.rst" and not blocks:
        pytest.skip("doe_coverage.rst holds no Python code: its tables name the test class that checks each design")
    assert blocks, f"no Python blocks found in {page}"
    monkeypatch.chdir(tmp_path)  # a page may write a file
    read_csv = pd.read_csv

    def offline_read_csv(source: object, **options: object) -> pd.DataFrame:
        if isinstance(source, str) and source.startswith(("http://", "https://")) and source not in BUNDLED:
            pytest.fail(f"{page} reads {source}: add its bundled copy to BUNDLED in tests/test_readme.py")
        return read_csv(BUNDLED.get(source, source), **options)

    monkeypatch.setattr(pd, "read_csv", offline_read_csv)
    namespace: dict[str, object] = {}
    compared, wrong = 0, []
    for start, code in blocks:
        rest = ""  # what the block prints that no comment shows
        shown = []  # (line number, shown, printed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for statement in ast.parse(code).body:
                ast.increment_lineno(statement, start)
                compiled = compile(ast.Module([statement], []), str(path), "exec")
                ast.increment_lineno(statement, -start)
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    exec(compiled, namespace)  # noqa: S102
                printed = out.getvalue()
                comment = shown_comment(code.splitlines(), statement) if printed else ""
                if comment:
                    shown.append((start + statement.end_lineno, comment, printed))
                else:
                    rest += printed
        ours = [w for w in caught if issubclass(w.category, DeprecationWarning) and "process_improve" in str(w.message)]
        assert not ours, f"{page}:{start} uses deprecated API: {ours[0].message}"
        line, block = shown_block(lines, start)
        if block:
            shown.append((line, block, rest))
        compared += len(shown)
        wrong += [f"{page}:{at} shows\n{text}\nbut prints\n{got}" for at, text, got in shown if not same(text, got)]
    assert not wrong, "\n\n".join(wrong)
    assert compared, f"{page} shows no output that this test compares"


def test_the_split_plot_page_randomizes_the_runs_within_their_whole_plots() -> None:
    """The run sheet holds the design's runs, each whole plot's together, in another order than the search's."""
    blocks = [code for _start, code in python_blocks(_PAGES / "split_plot_analysis.rst")]
    [last] = [i for i, code in enumerate(blocks) if "run_sheet = " in code]
    namespace: dict = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for code in blocks[: last + 1]:
            exec(code, namespace)  # noqa: S102
    design, run_sheet = pd.DataFrame(namespace["runs"]), pd.DataFrame(namespace["run_sheet"])
    columns = ["WholePlot", "Temperature", "Pressure", "Ratio"]
    pd.testing.assert_frame_equal(
        *(frame[columns].sort_values(columns).reset_index(drop=True) for frame in (design, run_sheet))
    )
    plot = run_sheet["WholePlot"]
    assert (plot != plot.shift()).sum() == plot.nunique()
    assert run_sheet["RunOrder"].tolist() == list(range(1, len(design) + 1))
    assert plot.tolist() != design["WholePlot"].tolist()
    assert run_sheet.index.is_unique
