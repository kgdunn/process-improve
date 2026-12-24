"""``web/second-opinion/bootstrap.py``, asked what the review page asks it, answered natively.

The page's Python runs one tool call at a time and then checks a review against the calls it made. The
recorder, the checker and the page that draws a review are the package's own reviewer
(``process_improve.review``), which the page's wheel carries. For a reader's own report it also takes the text
out of the file, answers each call of the language model that reviews it, and makes the study its link opens.
"""

from __future__ import annotations

import base64
import io
import json
import re
import sys
import unicodedata
import zipfile
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from process_improve._extras import _MissingExtra
from process_improve.review import brief, rules, schema
from process_improve.review import link as review_link
from tests.web._support import WEB, load_module

if TYPE_CHECKING:
    from types import ModuleType


@pytest.fixture(scope="module")
def glue() -> ModuleType:
    """Load the glue from its file, as the worker does."""
    return load_module("review_bootstrap", WEB / "second-opinion" / "bootstrap.py")


@pytest.fixture(scope="module")
def stored(build_script: ModuleType) -> dict[str, Any]:
    """Return what the build writes for the page: each tool's line, and the examples as they were stored."""
    return build_script.review_examples()


@pytest.fixture(scope="module")
def example(stored: dict[str, Any]) -> dict[str, Any]:
    """Return the stored example of a finished analysis, which the tests run again here."""
    return next(each for each in stored["examples"] if each["name"] == "seal-strength")


def ask(glue: ModuleType, fn: str, payload: dict) -> dict:
    """Call an entry point with a request, as the page does, and return its answer read back."""
    return json.loads(getattr(glue, fn)(json.dumps(payload)))


def made(glue: ModuleType, example: dict) -> list[dict]:
    """Make each call of the example, and return the trace's lines."""
    asked = [{key: call[key] for key in ("id", "tool", "input")} for call in example["calls"]]
    return [ask(glue, "api_call", call)["call"] for call in asked]


def test_every_tool_has_a_line_of_seven_to_ten_words(glue: ModuleType) -> None:
    tools = ask(glue, "api_tools", {})["tools"]
    assert [tool["name"] for tool in tools] == sorted(tool["name"] for tool in tools)
    # Tests of the registry add tools of their own to it, named for tests: they are no part of the package.
    tools = [tool for tool in tools if not tool["name"].startswith(("_", "test_"))]
    assert {tool["name"] for tool in tools} == set(glue.ABOUT), "a line for each tool of the package, and no other"
    lengths = {tool["name"]: len(tool["about"].split()) for tool in tools}
    assert {name: n for name, n in lengths.items() if not 7 <= n <= 10} == {}


@pytest.mark.slow
def test_a_call_returns_its_line_of_the_trace(glue: ModuleType, example: dict) -> None:
    lines = made(glue, example)
    assert [line["id"] for line in lines] == ["T1", "T2", "T3", "T4"]
    assert {line["outcome"] for line in lines} == {"ok"}
    assert all(isinstance(line["seconds"], float) and line["seconds"] >= 0 for line in lines)
    assert [line["refused_parts"] for line in lines] == [[], [], [], []]
    assert lines[0]["input"] == example["calls"][0]["input"]

    fit = example["calls"][1]
    corners = [run for run in fit["input"]["design_matrix"] if run["Temperature"] != 150]  # no centre runs
    asked = {"id": "T5", "tool": fit["tool"], "input": fit["input"] | {"design_matrix": corners}}
    line = ask(glue, "api_call", asked)["call"]
    assert (line["outcome"], line["refused_parts"]) == ("ok", ["curvature_test"]), "a part a tool refused is named"


@pytest.mark.slow
def test_a_review_is_checked_against_the_calls_made_here_and_drawn(glue: ModuleType, example: dict) -> None:
    lines = made(glue, example)
    report = ask(glue, "api_report", {**example, "calls": lines})
    assert report["ok"], report.get("error")
    assert report["rating"] == "Do not rely on the conclusions as written"
    assert report["html"].startswith("<!DOCTYPE html>")
    assert f'href="{example["link"].replace("&", "&amp;")}"' in report["html"]
    assert "numbers reproduced" in report["script"]

    changed = json.loads(json.dumps(example["review"]))
    changed["claims"][1]["recomputed"]["value"] = 123.456
    refused = ask(glue, "api_report", {**example, "review": changed, "calls": lines})
    assert not refused["ok"]
    assert "123.456 is not in the output" in refused["error"], "a number no call gave here stops the page"

    quoted = schema._quotations(schema.Review.model_validate(example["review"]))[0]
    misquoted = example["document"].replace(quoted, "")
    assert misquoted != example["document"]
    refused = ask(glue, "api_report", {**example, "calls": lines, "document": misquoted})
    assert not refused["ok"], "a quotation that is not in the document stops the page"


@pytest.mark.parametrize(
    ("fn", "payload", "reason"),
    [
        ("api_call", {"id": "X1", "tool": "evaluate_design", "input": {}}, "A call's id is T and a number"),
        ("api_call", {"id": "T1", "tool": "evaluate_design", "input": "a table"}, "gives its input as an object"),
        ("api_call", {"id": "T1", "tool": "evaluate_design"}, "input"),
        (
            "api_report",
            {"review": {}, "calls": [], "link": "javascript:alert(1)"},
            "links only to a study in Factorial",
        ),
        ("api_report", {"review": {}, "calls": [{}] * 201}, "at most 200 calls"),
        ("api_report", {"review": {}, "calls": []}, "validation error"),
    ],
)
def test_what_the_page_sends_is_checked(glue: ModuleType, fn: str, payload: dict, reason: str) -> None:
    answer = ask(glue, fn, payload)
    assert not answer["ok"]
    assert reason in answer["error"]


def test_a_request_must_be_an_object_of_a_size_the_page_sends(glue: ModuleType) -> None:
    assert "A request is a JSON object." in json.loads(glue.api_tools("[]"))["error"]
    assert "larger than the page sends" in json.loads(glue.api_call(" " * (glue.MAX_REQUEST + 1)))["error"]


def test_a_tool_that_is_unknown_or_refuses_is_a_row_not_an_error(glue: ModuleType) -> None:
    unknown = ask(glue, "api_call", {"id": "T1", "tool": "no_such_tool", "input": {}})
    assert unknown["ok"], "the call was made, and the table shows how it ended"
    assert unknown["call"]["outcome"] == "invalid"


def test_what_is_not_json_crosses_as_text_or_as_nothing(glue: ModuleType) -> None:
    cleaned = glue._clean({"a": float("nan"), "b": (1, float("inf")), 3: Path("x"), "c": None, "d": True})
    assert cleaned == {"a": None, "b": [1, None], "3": "x", "c": None, "d": True}


def test_the_build_stores_each_example_as_the_page_would_draw_it(
    build_script: ModuleType, glue: ModuleType, stored: dict, tmp_path: Path
) -> None:
    build_script.write_review(tmp_path)
    assert sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*.json")) == [
        "review/reviewer.json",  # where the relay reads it, under the page's address before 11 December 2026
        "second-opinion/examples.json",
    ]
    reviewer = json.loads((tmp_path / "review" / "reviewer.json").read_text(encoding="utf-8"))
    assert reviewer == brief(), "what the server's reviewer is told: the package's own instructions, tools and words"
    written = json.loads((tmp_path / "second-opinion" / "examples.json").read_text(encoding="utf-8"))
    assert written == stored
    assert written["tools"] == ask(glue, "api_tools", {})["tools"], "each tool's line, with no Python started"

    code = written["code"]
    assert code["commit"] == build_script.commit(), "the code a tool's name links to is the code of this build"
    assert sorted(code["tools"]) == [tool["name"] for tool in written["tools"]], "every tool has its code"
    # Tests of the registry add tools of their own to it, named for tests: they are no part of the package.
    package = {name: where for name, where in code["tools"].items() if not name.startswith(("_", "test_"))}
    assert set(package) == set(glue.ABOUT), "the tools of the package, each with its code"
    for where in package.values():
        path, line = where.split("#L")
        assert path.startswith("src/process_improve/"), where
        source = (build_script.ROOT / path).read_text(encoding="utf-8").splitlines()
        assert source[int(line) - 1].startswith("@tool_spec("), "the line the tool starts at"

    states = [each["review"]["reading"]["state"] for each in written["examples"]]
    assert states == sorted(states, key=["plan_only", "data_no_analysis", "analysis_done"].index), "a plan comes first"
    folders = {path.parent.name for path in build_script.REVIEW_EXAMPLES.glob("*/review.json")}
    assert {each["name"] for each in written["examples"]} == folders
    for each in written["examples"]:
        assert set(each) == {"name", "document", "calls", "review", "link", "said", "stored"}
        assert each["link"].startswith("https://factori.al/#c="), "every example opens in Factorial"
        assert all({"id", "tool", "started", "seconds", "outcome", "input", "output"} <= set(c) for c in each["calls"])
        drawn = ask(glue, "api_report", {key: each[key] for key in ("review", "calls", "document", "link", "said")})
        assert {key: drawn[key] for key in ("html", "script", "rating", "title")} == each["stored"], (
            "the page's own code"
        )


# --------------------------------------------------------------------------- a reader's own report
WORDS = "The strength of each seal was measured in newtons, three times at each setting of the sealing press. "
WORD_XML = """<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
            xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">
 <w:body>
  <w:p><w:r><w:t>Seal strength</w:t></w:r></w:p>
  <w:p><w:r><w:t xml:space="preserve">{words}</w:t></w:r><w:r><w:br/><w:t>A second line.</w:t></w:r></w:p>
  <w:sdt><w:sdtContent><w:p><w:r><w:t>Run</w:t><w:tab/><w:t>Strength</w:t></w:r></w:p></w:sdtContent></w:sdt>
  <w:tbl>
   <w:tr><w:tc><w:p><w:r><w:t>Temperature</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Strength</w:t></w:r></w:p></w:tc></w:tr>
   <w:tr><w:tc><w:p><w:r><w:t>150</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>21.4</w:t></w:r></w:p></w:tc></w:tr>
   <w:tr><w:tc><w:p><w:r><w:t>160</w:t><w:br/><w:t>(high)</w:t></w:r></w:p></w:tc>
    <w:tc><w:p><w:r><w:t xml:space="preserve">23.1 </w:t><w:cr/><w:t>(N)</w:t></w:r></w:p></w:tc></w:tr>
   <w:tr><w:tc><w:p><w:r><w:t>170</w:t><w:br/><w:br/><w:t>(a&#13;b)</w:t></w:r></w:p></w:tc>
    <w:tc><w:p><w:r><w:br/><w:cr/></w:r></w:p></w:tc></w:tr>
  </w:tbl>
  <w:p><m:oMath><m:r><m:t>y = 21.4 + 3.2x</m:t></m:r></m:oMath><w:r><w:delText>struck out</w:delText></w:r></w:p>
 </w:body>
</w:document>"""


def word_document(xml: str = WORD_XML.format(words=WORDS * 3), styles: str = "") -> bytes:
    """Return a Word document that holds ``xml`` as its text: a zip, with the files a reader takes from it."""
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", xml)
        if styles:
            archive.writestr("word/styles.xml", styles)
    return held.getvalue()


def workbook() -> bytes:
    """Return an Excel workbook of two sheets: a table of runs with an empty cell, and notes."""
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    runs = book.active
    runs.title = "Runs"
    for row in (["Run", "Temperature", "Strength"], [1, 150, 0.1 + 0.2], [2, None, 21.4], [None, None, None]):
        runs.append(row)
    notes = book.create_sheet("Notes")
    notes.append([WORDS * 3])
    held = io.BytesIO()
    book.save(held)
    return held.getvalue()


def pdf(lines: list[str]) -> bytes:
    """Return a PDF of one page that shows ``lines``, written out by hand with its table of where each part is."""
    shown = "BT /F1 11 Tf 72 760 Td 14 TL " + " ".join(f"({line}) Tj T*" for line in lines) + " ET"
    parts = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources 6 0 R >>",
        f"<< /Length {len(shown)} >>\nstream\n{shown}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        "<< /Font << /F1 5 0 R >> >>",
    ]
    file, starts = b"%PDF-1.4\n", []
    for number, part in enumerate(parts, start=1):
        starts.append(len(file))
        file += f"{number} 0 obj\n{part}\nendobj\n".encode()
    table = "".join(f"{start:010d} 00000 n \n" for start in starts)
    end = f"trailer\n<< /Size {len(parts) + 1} /Root 1 0 R >>\nstartxref\n{len(file)}\n%%EOF\n"
    return file + f"xref\n0 {len(parts) + 1}\n0000000000 65535 f \n{table}{end}".encode()


def read(glue: ModuleType, name: str, data: bytes, **more: Any) -> dict:  # noqa: ANN401 - what a request adds
    """Ask for a file's text as the page does: its name, and its bytes as base64."""
    return ask(glue, "api_read", {"name": name, "data": base64.b64encode(data).decode(), **more})


def test_a_word_document_is_read_as_its_paragraphs_and_the_rows_of_its_tables(glue: ModuleType) -> None:
    report = read(glue, "Report.DOCX", word_document())
    assert report["ok"], report.get("error")
    assert (report["kind"], report["characters"]) == ("docx", len(report["text"]))
    lines = report["text"].splitlines()
    assert lines[0] == "Seal strength"
    assert lines[1].startswith(WORDS)
    assert lines[2] == "A second line.", "a line break in a paragraph"
    assert lines[3] == "Run\tStrength", "a tab, and a paragraph inside a content control"
    rows = ["Temperature | Strength", "150 | 21.4", "160 (high) | 23.1 (N)", "170 (a b) |"]
    assert lines[4:8] == rows, "a table's row is one line: each run of line breaks in a cell is one space"
    assert lines[8] == "y = 21.4 + 3.2x", "an equation's text, and nothing that was struck out"
    assert report["shape"] == "pppprrrrp", "one character for each line: a paragraph, or a row of the table"


def run(text: str, how: str = "", style: str = "") -> str:
    """Return a run of a Word paragraph, ``how`` superscript or subscript, or so by the ``style`` of its characters."""
    said = f'<w:vertAlign w:val="{how}"/>' if how else ""
    said += f'<w:rStyle w:val="{style}"/>' if style else ""
    return f'<w:r><w:rPr>{said}</w:rPr><w:t xml:space="preserve">{text}</w:t></w:r>'


def up(text: str) -> str:
    return run(text, "superscript")


def down(text: str) -> str:
    return run(text, "subscript")


def math(text: str) -> str:
    return f"<m:r><m:t>{text}</m:t></m:r>"


def laid(kind: str, properties: str = "", **parts: str) -> str:
    """Return a part of a Word equation: ``f`` is a fraction, with its ``num`` and its ``den``."""
    held = "".join(f"<m:{name}>{part}</m:{name}>" for name, part in parts.items())
    return f"<m:{kind}><m:{kind}Pr>{properties}</m:{kind}Pr>{held}</m:{kind}>"


def text_of_word(glue: ModuleType, *paragraphs: str, styles: str = "") -> str:
    """Return what the page reads of a Word document with these paragraphs, after one that is long enough to review."""
    space = "http://schemas.openxmlformats.org"
    spaces = f'xmlns:w="{space}/wordprocessingml/2006/main" xmlns:m="{space}/officeDocument/2006/math"'
    spaces += f' xmlns:mc="{space}/markup-compatibility/2006"'
    held = "".join(part if part.startswith("<w:tbl>") else f"<w:p>{part}</w:p>" for part in paragraphs)
    xml = f"<w:document {spaces}><w:body><w:p>{run(WORDS * 3)}</w:p>{held}</w:body></w:document>"
    report = read(glue, "report.docx", word_document(xml, styles and f"<w:styles {spaces}>{styles}</w:styles>"))
    assert report["ok"], report.get("error")
    assert len(report["shape"]) == report["text"].count("\n") + 1
    return report["text"].split("\n", 1)[1]


HALVES = laid("f", num=math("3"), den=math("8"))


@pytest.mark.parametrize(
    ("paragraph", "read_as"),
    [
        # the powers and units of a result: 10-3, 104 mm2 and a 26-2 design, before
        (run("p = 1.5 x 10") + up("-3") + run(" and"), "p = 1.5 x 10^-3 and"),
        (run("10") + up("4") + run(" mm") + up("2") + run("."), "10^4 mm^2."),
        (run("A 2") + up("6") + up("-2") + run(" design"), "A 2^(6-2) design"),
        (run("10") + up("−3"), "10^−3"),  # noqa: RUF001 - a typeset minus sign
        (run("x") + up("2") + run("y"), "x^(2)y"),
        (run("N m") + up("-1 ") + run("s"), "N m^-1 s"),
        (
            run("x") + down("1") + run(" and x") + down("i,j") + run(", H") + down("0") + run(":"),
            "x_1 and x_(i,j), H_0:",
        ),
        (run("s") + down("p") + up("2"), "s_p^2"),
        (run("the 5") + up("th") + run(" run"), "the 5th run"),
        (run("Yield") + up("*") + run(" 12") + up(" ") + run("kg"), "Yield^* 12 kg"),
        (run("10") + run("5", style="Raised") + run(" x") + run("2", style="Plain"), "10^5 x2"),
        (run("10") + run("5", "baseline", "Raised"), "105"),
        (run("2") + "<w:r><w:noBreakHyphen/></w:r>" + run("3 bar"), "2-3 bar"),
        # equations: 124, s=3852 and F=S1S2, before
        (run("F = ") + f"<m:oMath>{laid('f', num=math('12'), den=math('4'))}</m:oMath>", "F = 12/4"),
        (math("s=") + HALVES + laid("sSup", e=math("5"), sup=math("2")), "s=(3/8)5^2"),
        (run("2") + HALVES + run(" in"), "2(3/8) in"),
        (HALVES + HALVES, "(3/8)(3/8)"),
        (math("1+") + HALVES + math("+2"), "1+3/8+2"),
        (laid("f", num=math("a+b"), den=math("2")), "(a+b)/2"),
        (laid("f", '<m:type m:val="noBar"/>', num=math("6"), den=math("2")), "(6 over 2)"),
        (laid("sSup", e=HALVES, sup=math("n-1")), "(3/8)^(n-1)"),
        (laid("sSup", e=laid("d", e=HALVES), sup=math("2")) + math("7"), "(3/8)^(2)7"),
        (laid("sSub", e=math("t"), sub=math("0.025")), "t_0.025"),
        (laid("sSubSup", e=math("x"), sub=math("1"), sup=math("2")), "x_1^2"),
        (laid("sPre", sub=math("6"), sup=math("12"), e=math("C")), "_6^(12)C"),
        (laid("rad", e=math("5")) + laid("rad", deg=math("3"), e=math("8")), "√(5)(8)^(1/3)"),
        (laid("d", '<m:begChr m:val="["/><m:endChr m:val="]"/>', e=math("1,2")), "[1,2]"),
        (laid("d", e=laid("d", e=math("a")) + math("+") + laid("d", e=math("b"))), "((a)+(b))"),
        (laid("rad", e=laid("d", e=math("a")) + laid("d", e=math("b"))), "√((a)(b))"),
        (laid("nary", '<m:chr m:val="∑"/>', sub=math("i=1"), sup=math("4"), e=math("y")), "∑_(i=1)^4 y"),
        (laid("func", fName=math("ln"), e=math("2")) + math("3"), "ln(2)3"),
        (laid("limLow", e=math("min"), lim=math("x")), "min_x"),
        (laid("limUpp", e=math("y"), lim=math("2")), "y^2"),
        (laid("bar", '<m:pos m:val="top"/>', e=math("y")) + math("=4"), "ȳ=4"),
        (laid("bar", e=math("y")) + laid("acc", e=math("y")), "yŷ"),
        ("<m:m><m:mr><m:e><m:r><m:t>1</m:t></m:r></m:e><m:e><m:r><m:t>2</m:t></m:r></m:e></m:mr></m:m>", "[1 2]"),
        ("<m:eqArr><m:e><m:r><m:t>a=1</m:t></m:r></m:e><m:e><m:r><m:t>2b=3</m:t></m:r></m:e></m:eqArr>", "a=1; 2b=3"),
        (laid("borderBox", e=math("F=9")), "F=9"),
        (laid("rad", e="") + math("5"), "√()5"),  # a box of the equation that was never filled
    ],
)
def test_the_numbers_of_a_word_document_are_the_ones_it_shows(glue: ModuleType, paragraph: str, read_as: str) -> None:
    """The text of every run was joined with nothing between, so the review compared other numbers with the tools'."""
    styles = "".join(
        f'<w:style w:type="character" w:styleId="{name}"><w:name w:val="{name}"/><w:rPr>{how}</w:rPr></w:style>'
        for name, how in (("Raised", '<w:vertAlign w:val="superscript"/>'), ("Plain", ""))
    )
    text = text_of_word(glue, paragraph, styles=styles)
    assert unicodedata.normalize("NFC", text) == read_as


def test_a_table_of_a_word_document_keeps_its_powers_and_a_text_box_is_read_once(glue: ModuleType) -> None:
    cells = [run("Area (mm") + up("2") + run(")"), run("p"), run("10") + up("4"), run("2 x 10") + up("-4")]
    row = "<w:tr><w:tc><w:p>{}</w:p></w:tc><w:tc><w:p>{}</w:p></w:tc></w:tr>"
    table = f"<w:tbl>{row.format(*cells[:2])}{row.format(*cells[2:])}</w:tbl>"
    box = f"<w:txbxContent><w:p>{run('s = 0.21')}</w:p><w:p>{run('n = 3')}</w:p></w:txbxContent>"
    twice = (
        "<w:r><mc:AlternateContent><mc:Choice>{}</mc:Choice><mc:Fallback>{}</mc:Fallback></mc:AlternateContent></w:r>"
    )
    text = text_of_word(
        glue, table, run("See the box.") + twice.format(box, box) + run("4 runs"), twice.format("", box)
    )
    lines = [line for line in text.splitlines() if line]
    assert lines[:2] == ["Area (mm^2) | p", "10^4 | 2 x 10^-4"]
    assert lines[2:] == ["See the box.", "s = 0.21", "n = 3", "4 runs", "s = 0.21", "n = 3"], (
        "the old form, for want of one"
    )
    assert schema._words("an area of 10^4 mm^2") in schema._words("It has an area of 10^4\nmm^2."), "it can be quoted"


def styled_word_document(styles: bool = True, padding: int = 0) -> bytes:
    """Return a Word document with a title, a heading, a list and a table, in styles named as German Word names them.

    ``padding`` is how many spaces its styles hold beside their names: a file of styles as large as one likes.
    """
    space = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    styled = '<w:style w:styleId="{id}"><w:name w:val="{name}"/></w:style>'
    names = {"Titel": "Title", "berschrift2": "heading 2", "Listenabsatz": "List Paragraph"}
    named = "".join(styled.format(id=key, name=name) for key, name in names.items())

    def paragraph(text: str, style: str = "", more: str = "") -> str:
        of = f'<w:pStyle w:val="{style}"/>' if style else ""
        return f"<w:p><w:pPr>{of}{more}</w:pPr><w:r><w:t>{text}</w:t></w:r></w:p>"

    listed = '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr>'
    row = "<w:tr><w:tc>{}</w:tc><w:tc>{}</w:tc></w:tr>"
    body = [
        paragraph("\t"),  # a line of white space alone: the text loses it, and so does the shape
        paragraph("Seal strength", "Titel"),
        paragraph(WORDS * 3),
        paragraph(""),
        paragraph("The runs", "berschrift2"),
        paragraph("Eight runs", "Listenabsatz", listed),
        paragraph("y = b0 + b1*x1 + b2*x2", "Listenabsatz", listed),
        f"<w:tbl>{row.format(paragraph('Run'), paragraph('Strength'))}",
        f"{row.format(paragraph('1'), paragraph('21.4'))}</w:tbl>",
        paragraph("A heading of a style the file does not hold", "Heading9"),
    ]
    xml = f"<w:document {space}><w:body>{''.join(body)}</w:body></w:document>"
    return word_document(xml, f"<w:styles {space}>{named}{' ' * padding}</w:styles>" if styles else "")


def test_a_word_document_s_lines_are_told_apart_for_the_page_and_its_text_is_not_changed(glue: ModuleType) -> None:
    """Headings by the style's name, which no language of Word changes, items of a list, and rows of a table."""
    report = read(glue, "report.docx", styled_word_document())
    assert report["ok"], report.get("error")
    lines = report["text"].split("\n")
    assert lines[:2] == ["Seal strength", (WORDS * 3).strip()], "the text is what it was"
    listed = ["Eight runs", "y = b0 + b1*x1 + b2*x2"]
    assert lines[2:] == ["", "The runs", *listed, "Run | Strength", "1 | 21.4", lines[-1]]
    assert report["shape"] == "1p 2iirrp", "one character for each line"
    assert read(glue, "report.docx", styled_word_document(styles=False))["shape"] == "pp piirrp", "no heading"
    plain, broken = (read(glue, "report.docx", word_document(styles=styles)) for styles in ("", "<w:styles"))
    assert broken == plain, "styles that cannot be read: the words are read all the same, with no heading"


def test_styles_too_large_to_unpack_are_not_read_and_the_words_are(
    glue: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    large = styled_word_document(padding=50_000)
    assert read(glue, "report.docx", large)["shape"] == "1p 2iirrp", "styles of any size the limit allows are read"
    monkeypatch.setattr(glue, "MAX_UNPACKED", 40_000)  # more than the text unpacks to, less than its styles
    assert read(glue, "report.docx", large) == read(glue, "report.docx", styled_word_document(styles=False))


def test_a_workbook_is_read_sheet_by_sheet_with_its_cells_in_their_columns(glue: ModuleType) -> None:
    report = read(glue, "runs.xlsx", workbook())
    assert report["ok"], report.get("error")
    assert report["shape"] == "mcccmc", "a mark where a sheet starts, and its rows"
    lines = report["text"].splitlines()
    assert lines[:4] == ["[sheet Runs]", "Run\tTemperature\tStrength", "1\t150\t0.3", "2\t\t21.4"], (
        "a number without its noise, an empty cell in its place, and no empty row"
    )
    assert lines[4] == "[sheet Notes]"
    assert report["kind"] == "xlsx"


def test_a_pdf_is_read_page_by_page(glue: ModuleType) -> None:
    pytest.importorskip("pypdf")
    words = WORDS.split(". ", maxsplit=1)[0].replace(",", "")
    report = read(glue, "report.pdf", pdf([f"{words} {line}" for line in range(6)]))
    assert report["ok"], report.get("error")
    lines = report["text"].splitlines()
    assert lines[0] == "[page 1]"
    assert lines[1:] == [f"{words} {line}" for line in range(6)]
    assert (report["kind"], report["shape"]) == ("pdf", "mssssss"), "a mark where a page starts, and its lines as set"


@pytest.mark.parametrize("name", ["notes.txt", "report.md", "runs.csv"])
def test_plain_text_is_read_as_it_is_without_its_padding(glue: ModuleType, name: str) -> None:
    padded = f"\ufeff\n\n{WORDS * 3}\n\n\n\nRun        Strength   \n1          21.4\n"
    report = read(glue, name, padded.encode())
    assert report["ok"], report.get("error")
    assert report["kind"] == "text"
    assert report["text"] == f"{(WORDS * 3).strip()}\n\nRun  Strength\n1  21.4"
    old = read(glue, name, (WORDS * 3 + "caf\xe9").encode("cp1252"))
    assert old["text"].endswith("caf\xe9"), "a file a spreadsheet saved before UTF-8 was its default"


def test_a_report_a_review_cannot_read_is_refused_with_what_to_do(glue: ModuleType) -> None:
    def refused(name: str, data: bytes, **more: Any) -> str:  # noqa: ANN401
        answer = read(glue, name, data, **more)
        assert not answer["ok"]
        return answer["error"]

    assert "a Word document (.docx), a PDF or an Excel workbook (.xlsx)" in refused("report.pages", b"x")
    assert "a Word document (.docx), a PDF" in refused("report", b"x"), "a name with no ending"
    assert "at most 10 MB" in refused("report.txt", b" " * (glue.MAX_FILE + 1))
    long = refused("report.txt", (WORDS * 30).encode(), most=1000)
    assert "more than 1,000 characters" in long
    assert "only the pages about the experiment" in long
    assert "Almost no text was found" in refused("report.txt", b"Figure 1.")
    assert "could not be read as a Word document (BadZipFile" in refused("report.docx", b"not a zip")
    assert "could not be read as a Word document (KeyError" in refused("report.docx", workbook()), (
        "a zip of another kind"
    )
    assert "could not be read as a Word document (ParseError" in refused("report.docx", word_document("<w:p>"))
    assert "a file's name, and its bytes as base64" in ask(glue, "api_read", {"name": "a.txt", "data": 7})["error"]
    assert "a whole number" in refused("report.txt", b"x", most="many")
    assert not ask(glue, "api_read", {"name": "report.txt", "data": "not base64!"})["ok"]


def test_a_locked_pdf_is_refused_and_one_locked_against_printing_alone_is_read(glue: ModuleType) -> None:
    pypdf = pytest.importorskip("pypdf")
    words = WORDS.split(". ", maxsplit=1)[0].replace(",", "")

    def locked(password: str) -> bytes:
        writer = pypdf.PdfWriter(clone_from=io.BytesIO(pdf([f"{words} {line}" for line in range(6)])))
        writer.encrypt(user_password=password, owner_password="owner", algorithm="RC4-128")  # noqa: S106
        held = io.BytesIO()
        writer.write(held)
        return held.getvalue()

    answer = read(glue, "report.pdf", locked("secret"))
    assert not answer["ok"]
    assert "locked with a password" in answer["error"]
    assert read(glue, "report.pdf", locked(""))["ok"], "no password is asked to open it"


def test_a_package_a_report_is_read_with_is_asked_for_when_it_is_not_there(glue: ModuleType, monkeypatch) -> None:
    def absent(name: str) -> None:
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr(glue.importlib, "import_module", absent)
    assert json.loads(glue.api_read(json.dumps({"name": "r.pdf", "data": ""}))) == {"needs": "pypdf"}
    assert json.loads(glue.api_read(json.dumps({"name": "r.xlsx", "data": ""}))) == {"needs": "openpyxl"}
    glue.installed(json.dumps(["pypdf"]))  # the worker says so once it is in: nothing here waits for it

    def other(_: dict) -> dict:
        raise ModuleNotFoundError("No module named 'elsewhere'", name="elsewhere")

    with pytest.raises(ModuleNotFoundError):  # a package the page does not install is a fault, not a wait
        glue._reply(other, "{}")


def test_a_tool_that_lacks_what_it_draws_a_chart_with_is_asked_for_again_and_not_written_down_as_a_fault(
    glue: ModuleType, monkeypatch
) -> None:
    runs = [{"Temperature": low, "Pressure": high} for low in (-1, 1) for high in (-1, 1)]
    asked = {"id": "T1", "tool": "visualize_doe", "input": {"plot_type": "design_points", "design_data": runs}}
    drawn = json.loads(glue.api_call(json.dumps(asked)))
    assert (drawn["ok"], drawn["call"]["outcome"]) == (True, "ok"), "with plotly there, the chart is drawn"

    # As under Pyodide, where start-up leaves plotly out: each module of the library holds a stand-in for it.
    for name, module in list(sys.modules.items()):
        for held in glue.FROM_PLOTLY if name.startswith("process_improve.") else ():
            if held in vars(module):
                monkeypatch.setattr(module, held, _MissingExtra("plotly", "plotting"))
    assert json.loads(glue.api_call(json.dumps(asked))) == {"needs": "plotly"}
    answer = {"name": "call", "input": {"tool": asked["tool"], "input": asked["input"]}, "id": "T1"}
    assert json.loads(glue.api_answer(json.dumps(answer))) == {"needs": "plotly"}, "the model's own call too"
    glue.installed(json.dumps(["openpyxl"]))
    assert json.loads(glue.api_call(json.dumps(asked))) == {"needs": "plotly"}, "another package does not mend it"
    glue.installed(json.dumps(["plotly"]))  # the worker says so once it is in, then makes the call again
    again = json.loads(glue.api_call(json.dumps(asked)))["call"]
    assert (again["outcome"], again["output"]) == ("ok", drawn["call"]["output"])

    def lacking(module: str) -> dict:
        said = {"error": f"ModuleNotFoundError: No module named '{module}'"}
        monkeypatch.setattr(glue.recorder, "run", lambda *_: drawn["call"] | {"outcome": "crashed", "output": said})
        return json.loads(glue.api_call(json.dumps(asked)))

    assert lacking("plotly.graph_objects") == {"needs": "plotly"}, "Python's own words for it, too"
    # A module the page does not install is a fault of the tool, written down as any other.
    fault = lacking("elsewhere")
    assert (fault["ok"], fault["call"]["outcome"]) == (True, "crashed")
    assert fault["call"]["output"] == {"error": "ModuleNotFoundError: No module named 'elsewhere'"}


def test_the_glue_knows_every_name_the_library_holds_plotly_under(glue: ModuleType) -> None:
    held, stand_in = set(), re.compile(r'^ +(\w+) = _MissingExtra\("plotly"', re.MULTILINE)
    for path in (WEB.parent / "src" / "process_improve").rglob("*.py"):
        held |= set(stand_in.findall(path.read_text(encoding="utf-8")))
    assert held == set(glue.FROM_PLOTLY), "a module imported before plotly was installed keeps its stand-in"


# --------------------------------------------------------------------------- the model's three calls
def test_a_tool_s_inputs_are_given_as_the_spec_command_prints_them(glue: ModuleType, capsys) -> None:
    from process_improve.review import __main__ as command

    answer = ask(glue, "api_answer", {"name": "spec", "input": {"tool": "evaluate_design"}})
    assert answer["ok"], answer.get("error")
    command.main(["spec", "evaluate_design"])
    assert answer["result"]["output"] == capsys.readouterr().out.rstrip("\n")
    assert answer["result"] | {"output": "", "seconds": 0} == {
        "output": "",
        "error": False,
        "outcome": "ok",
        "seconds": 0,
        "refused_parts": 0,
        "passed": False,
    }
    assert "call" not in answer, "reading a tool's inputs is no line of the trace"

    unknown = ask(glue, "api_answer", {"name": "spec", "input": {"tool": "no_such_tool"}})["result"]
    assert (unknown["error"], unknown["outcome"]) == (True, "invalid")
    assert unknown["output"].startswith("no tool is named 'no_such_tool'")


@pytest.mark.slow
def test_a_call_is_answered_as_the_call_command_prints_it_and_kept_as_a_line(glue: ModuleType, example: dict) -> None:
    first = example["calls"][0]
    asked = {"name": "call", "id": "T1", "input": {"tool": first["tool"], "input": first["input"]}}
    answer = ask(glue, "api_answer", asked)
    assert answer["ok"], answer.get("error")
    line, result = answer["call"], answer["result"]
    assert (line["id"], line["tool"], line["outcome"]) == ("T1", first["tool"], "ok")
    head, _, output = result["output"].partition("\n")
    assert head == f"T1 ok {line['seconds']} s"
    assert json.loads(output) == line["output"]
    assert (result["error"], result["outcome"], result["seconds"]) == (False, "ok", line["seconds"])

    fit = example["calls"][1]
    corners = [run for run in fit["input"]["design_matrix"] if run["Temperature"] != 150]
    asked = {
        "name": "call",
        "id": "T2",
        "input": {"tool": fit["tool"], "input": fit["input"] | {"design_matrix": corners}},
    }
    assert ask(glue, "api_answer", asked)["result"]["refused_parts"] == 1, "how many parts a tool refused"

    unknown = ask(glue, "api_answer", {"name": "call", "id": "T3", "input": {"tool": "no_such_tool", "input": {}}})
    assert (unknown["result"]["error"], unknown["result"]["outcome"]) == (True, "invalid")
    assert unknown["result"]["output"].startswith("T3 invalid ")
    assert unknown["call"]["outcome"] == "invalid", "a call that did not end well is a row of the table all the same"


def test_a_long_answer_is_cut_for_the_model_and_kept_whole_in_the_trace(glue: ModuleType, monkeypatch) -> None:
    monkeypatch.setattr(glue, "SAID_MOST", 80)
    answer = ask(glue, "api_answer", {"name": "call", "id": "T1", "input": {"tool": "no_such_tool", "input": {}}})
    said, whole = answer["result"]["output"], answer["call"]["output"]["error"]
    assert len(whole) > 80
    head, _, note = said.partition("\n[cut: ")
    assert len(head) == 80
    assert (
        note == f"the answer holds {len(glue.recorder.printed(answer['call']))} characters, and its first 80 are here]"
    )


@pytest.mark.slow
def test_a_review_is_checked_as_the_check_command_checks_it(glue: ModuleType, example: dict) -> None:
    lines = made(glue, example)
    asked = {"name": "check", "input": {"review": example["review"]}, "calls": lines, "document": example["document"]}
    passed = ask(glue, "api_answer", asked)["result"]
    assert passed["output"] == "OK: Do not rely on the conclusions as written"
    assert (passed["passed"], passed["outcome"], passed["error"]) == (True, "passed", False)

    changed = json.loads(json.dumps(example["review"]))
    changed["claims"][1]["recomputed"]["value"] = 123.456
    failed = ask(glue, "api_answer", asked | {"input": {"review": changed}})["result"]
    assert (failed["passed"], failed["outcome"], failed["error"]) == (False, "failed", True)
    assert "123.456 is not in the output" in failed["output"], "what to fix, in the checker's words"

    unfit = ask(glue, "api_answer", asked | {"input": {"review": {"title": "No review"}}})["result"]
    assert unfit["output"].startswith("the review does not fit the structure:")
    assert not unfit["passed"]

    misquoted = example["document"].replace(schema._quotations(schema.Review.model_validate(example["review"]))[0], "")
    assert (
        "quotation not in the document" in ask(glue, "api_answer", asked | {"document": misquoted})["result"]["output"]
    )


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        ({"name": "page", "input": {}}, "three tools: spec, call and check"),
        ({"name": "spec", "input": "evaluate_design"}, "A call's input is an object"),
        ({"name": "spec", "input": {}}, "tool"),
        (
            {"name": "call", "id": "one", "input": {"tool": "evaluate_design", "input": {}}},
            "A call's id is T and a number",
        ),
        ({"name": "call", "input": {"tool": "evaluate_design", "input": {}}}, "id"),
        ({"name": "check", "input": {"review": {}}, "calls": [{}] * 201}, "at most 200 calls"),
        ({"name": "check", "input": {"review": {}}}, "calls"),
    ],
)
def test_what_the_model_asks_is_checked_before_it_is_answered(glue: ModuleType, payload: dict, reason: str) -> None:
    answer = ask(glue, "api_answer", payload)
    assert not answer["ok"]
    assert reason in answer["error"]


# --------------------------------------------------------------------------- the study a link opens
def unpacked(link: str) -> dict:
    """Return the study a link to Factorial holds: what the app reads after the ``#c=``."""
    packed = link.partition("#c=")[2]
    return json.loads(zlib.decompress(base64.urlsafe_b64decode(packed + "=" * (-len(packed) % 4)), -15))


@pytest.fixture(scope="module")
def app() -> ModuleType:
    """Load the designed-experiments page's own Python, as the review page's worker does for a review's link."""
    return load_module("review_app_bootstrap", WEB / "bootstrap.py")


def test_the_study_of_a_review_is_made_by_the_apps_own_python(
    glue: ModuleType, app: ModuleType, build_script: ModuleType, stored: dict, monkeypatch
) -> None:
    monkeypatch.setattr(glue, "_APP", [])
    asked = {"review": stored["examples"][0]["review"], "calls": stored["examples"][0]["calls"]}
    absent = ask(glue, "api_study", asked)
    assert not absent["ok"]
    assert "is not here to make the study" in absent["error"]

    app._NOT_YET.waiting.add("openpyxl")  # as in a browser, where it was absent when the app's Python was loaded
    glue.designs_from(app)
    assert app._NOT_YET.waiting == set(), "nothing is installed here while a call runs, so nothing is refused"
    for each in stored["examples"]:
        made = ask(glue, "api_study", {"review": each["review"], "calls": each["calls"]})
        assert made["ok"], made.get("error")
        assert made["said"] == each["said"]
        study = build_script._campaign(made["title"], made["design"], made["responses"])
        assert study == unpacked(each["link"]), "the study the build's link opens"


def test_a_review_with_no_runs_or_with_runs_the_app_refuses_has_no_study(
    glue: ModuleType, app: ModuleType, example: dict
) -> None:
    glue.designs_from(app)
    none = ask(glue, "api_study", {"review": example["review"], "calls": []})
    assert (none["ok"], none["design"], none["said"]) == (True, None, review_link.NO_RUNS)

    fit = next(call for call in example["calls"] if call["tool"] == "analyze_experiment")
    one_run = fit | {"input": fit["input"] | {"design_matrix": fit["input"]["design_matrix"][:1]}}
    refused = ask(glue, "api_study", {"review": example["review"] | {"claims": []}, "calls": [one_run]})
    assert refused["ok"]
    assert refused["design"] is None
    assert refused["said"].startswith(f"{review_link.REFUSED}: ")


# --------------------------------------------------------------------------- a table of runs, reviewed by fixed rules


def pasted(example: dict) -> str:
    """Return an example's table of runs as a spreadsheet's cells are pasted: a tab between cells, a line a row."""
    data = example["review"]["reading"]["datasets"][0]
    return "\n".join("\t".join(str(cell) for cell in row) for row in [data["columns"], *data["rows"]])


#: What the page's reader takes each column of an example's table to be, before the reader corrects it.
GUESSED = {
    "seal-strength": ["ignore", "factor", "factor", "factor", "response"],
    "moulded-cover": ["ignore", "block", "factor", "factor", "factor", "response"],  # the day groups the runs
    "milk-powder": ["ignore", "factor", "factor", "factor", "factor", "factor"],  # a plan: it holds no result
}


def test_a_table_is_read_by_the_apps_own_python_and_each_column_is_guessed(
    glue: ModuleType, app: ModuleType, stored: dict, monkeypatch
) -> None:
    monkeypatch.setattr(glue, "_APP", [])
    absent = ask(glue, "api_table", {"text": "A\tY\n1\t2\n"})
    assert not absent["ok"]
    assert absent["error"] == "The designed-experiments page's Python is not here to read the table."

    glue.designs_from(app)
    for example in stored["examples"]:
        read = ask(glue, "api_table", {"text": pasted(example)})
        assert read["ok"], read.get("error")
        assert [column["role"] for column in read["columns"]] == GUESSED[example["name"]], example["name"]
        assert read["rows"] == example["review"]["reading"]["datasets"][0]["rows"]
        assert set(read["columns"][0]) == {"name", "units", "role", "kind", "settings", "read_as"}

    text = "Temperature (°C),Whole plot,Yield [%]\n140,1,51.2\n160,1,60.5\n140,2,50.9\n"
    headed = ask(glue, "api_table", {"text": text})
    assert [(c["name"], c["units"], c["role"]) for c in headed["columns"]] == [
        ("Temperature", "°C", "factor"),
        ("Whole plot", "", "ignore"),  # the rules know no split plot: the reader is not offered one
        ("Yield", "%", "response"),
    ]
    text = "Std order,RunOrder,Run,Temperature,Yield\n1,3,1,140,51.2\n2,1,2,160,60.5\n3,4,3,140,50.9\n4,2,4,160,61.0\n"
    ordered = ask(glue, "api_table", {"text": text})
    assert [column["role"] for column in ordered["columns"]] == ["ignore", "order", "ignore", "factor", "response"]
    # A heading the app's reader takes for a factor: the run order still does not make the result a factor.
    text = "Run_Order,Temperature,Yield\n3,140,51.2\n1,160,60.5\n4,140,50.9\n2,160,61.0\n"
    assert [column["role"] for column in ask(glue, "api_table", {"text": text})["columns"]] == [
        *("order", "factor", "response")
    ]
    # An order that starts again in each block, or has a blank, is the reader's to name.
    text = "Day,Run order,Temperature,Yield\n1,1,140,51.2\n1,2,160,60.5\n2,1,140,50.9\n2,2,160,61.0\n"
    assert "order" not in [column["role"] for column in ask(glue, "api_table", {"text": text})["columns"]]
    # A cell that can be read two ways comes with how it was read, for the form to say.
    thousands = ask(glue, "api_table", {"text": "A\ty\n1\t1,050\n2\t1,120\n1\t950\n2\t990\n"})["columns"]
    assert thousands[0]["read_as"] is None
    assert thousands[1]["read_as"].startswith("Read with a decimal comma: 1,050 as 1.05; 1,120 as 1.12. ")
    # A whole number that no float holds is still a result.
    long = ask(glue, "api_table", {"text": "A,y\n1,12345678901234567\n2,1.5\n1,2.5\n2,3.5\n"})
    assert [row[1] for row in long["rows"]] == [12345678901234567.0, 1.5, 2.5, 3.5]
    kept = rules.read({"columns": long["columns"], "rows": long["rows"]}).rows
    assert [run["y"] for run in kept] == [12345678901234567.0, 1.5, 2.5, 3.5]
    refused = ask(glue, "api_table", {"text": "   "})
    assert not refused["ok"]
    assert refused["error"] == "There is no table to read: paste one, or choose a .csv or .xlsx file."


def test_a_workbook_s_table_is_read_and_what_reads_it_is_asked_for_when_it_is_not_there(
    glue: ModuleType, app: ModuleType, monkeypatch
) -> None:
    glue.designs_from(app)
    read = ask(glue, "api_table", {"xlsx_base64": base64.b64encode(workbook()).decode()})
    assert read["ok"], read.get("error")
    assert read["sheets"]
    assert read["sheet"] == read["sheets"][0]
    assert len(read["rows"][0]) == len(read["columns"])

    monkeypatch.setattr(app, "api_read_table", lambda _: json.dumps({"ok": False, "needs": "openpyxl"}))
    asked_again = ask(glue, "api_table", {"xlsx_base64": "AAAA"})
    assert asked_again == {"needs": "openpyxl"}, "the worker installs it, and asks again"


#: A table small enough to write out: a 2^2 factorial with a centre run, and its result.
SMALL = {
    "columns": [{"name": "A", "role": "factor"}, {"name": "B", "role": "factor"}, {"name": "Y", "role": "response"}],
    "rows": [[1, 1, 5.1], [2, 1, 6.3], [1, 2, 5.6], [2, 2, 7.2], [1.5, 1.5, 6.0]],
}


def by_rule(glue: ModuleType, table: dict, report: str = "") -> tuple[dict, list[dict]]:
    """Review a table as the page does: ask for the plan, make its calls, and ask again until it holds no new call."""
    made: list[dict] = []
    while True:
        plan = ask(glue, "api_rules_plan", {"table": table, "calls": made, "report": report})
        assert plan["ok"], plan.get("error")
        new = [call for call in plan["calls"] if call["id"] not in {record["id"] for record in made}]
        if not new:
            break
        assert all(call["why"] for call in new), "each call says why the rules ask for it"
        made += [ask(glue, "api_call", {key: call[key] for key in ("id", "tool", "input")})["call"] for call in new]
    written = ask(glue, "api_rules_review", {"table": table, "calls": made, "report": report})
    assert written["ok"], written.get("error")
    return written, made


@pytest.mark.slow
def test_a_table_is_reviewed_by_rule_call_by_call_and_its_review_passes_the_checker(
    glue: ModuleType, app: ModuleType, stored: dict
) -> None:
    glue.designs_from(app)
    cover = next(each for each in stored["examples"] if each["name"] == "moulded-cover")
    read = ask(glue, "api_table", {"text": pasted(cover)})
    table = {"title": "Moulded cover", "columns": read["columns"], "rows": read["rows"], "in_run_order": True}
    written, made = by_rule(glue, table)
    assert [call["id"] for call in made] == ["T1", "T2", "T3", "T4"], "what the fit gave asked for a fit without a run"
    assert written["review"]["title"] == "Moulded cover"
    assert written["review"]["summary"].startswith("Written by fixed rules")
    assert written["document"] == rules.document_of(table)
    drawn = ask(glue, "api_report", {"review": written["review"], "calls": made, "document": written["document"]})
    assert drawn["ok"], drawn.get("error")
    assert drawn["rating"]
    study = ask(glue, "api_study", {"review": written["review"], "calls": made})
    assert study["ok"], study.get("error")
    assert study["design"], "its runs open in Factorial"


@pytest.mark.slow
def test_a_report_given_with_a_table_has_its_numbers_compared_and_is_quoted(
    glue: ModuleType, app: ModuleType, example: dict
) -> None:
    glue.designs_from(app)
    read = ask(glue, "api_table", {"text": pasted(example)})
    table = {"title": "", "columns": read["columns"], "rows": read["rows"], "in_run_order": True}
    written, made = by_rule(glue, table, example["document"])
    assert written["document"] == rules.document_of(table, example["document"])
    assert written["document"].endswith(example["document"])
    differs = [claim for claim in written["review"]["claims"] if claim["status"] == "differs"]
    assert any("6.60" in json.dumps(claim) for claim in differs), "the effect the report misprints"
    drawn = ask(glue, "api_report", {"review": written["review"], "calls": made, "document": written["document"]})
    assert drawn["ok"], drawn.get("error")


@pytest.mark.parametrize(
    ("fn", "payload", "reason"),
    [
        ("api_rules_plan", {"table": [], "calls": []}, "A review by rule takes a table"),
        ("api_rules_plan", {"table": {}, "calls": [{}] * 201}, "at most 200 calls"),
        ("api_rules_plan", {"table": {"columns": [], "rows": []}}, "A table needs a factor"),
        ("api_rules_plan", {"calls": []}, "table"),
        ("api_rules_plan", {"table": SMALL, "calls": [], "report": 7}, "A report is text"),
        ("api_rules_review", {"table": {}, "calls": {}}, "A review by rule takes a table"),
        ("api_rules_review", {"table": SMALL, "calls": [], "report": 7}, "A report is text"),
        ("api_rules_review", {"table": SMALL, "calls": [], "report": "x" * 200_001}, "at most 200000 characters"),
    ],
)
def test_what_the_page_sends_for_a_review_by_rule_is_checked(
    glue: ModuleType, fn: str, payload: dict, reason: str
) -> None:
    refused = ask(glue, fn, payload)
    assert not refused["ok"]
    assert reason in refused["error"]


def test_a_report_of_a_smaller_model_asks_for_a_fit_of_its_terms(glue: ModuleType) -> None:
    asked = [
        {"table": SMALL, "calls": [], "report": text} for text in ("", "| Term | Effect |\n|---|---|\n| A | 1.4 |")
    ]
    alone, beside = (
        [call["input"].get("model") for call in ask(glue, "api_rules_plan", each)["calls"]] for each in asked
    )
    assert "A" not in alone
    assert beside == [*alone, "A"]


def test_a_table_no_call_was_made_for_is_reviewed_as_far_as_the_rules_can_tell(glue: ModuleType) -> None:
    written = ask(glue, "api_rules_review", {"table": SMALL, "calls": []})
    assert written["ok"], written.get("error")
    statuses = {check["id"]: check["status"] for check in written["review"]["checks"]}
    assert "ok" not in statuses.values() or statuses["design_as_stated"] == "cannot_tell"
    assert schema.checked(written["review"], {}, written["document"])[0], "and what it says holds without a call"
