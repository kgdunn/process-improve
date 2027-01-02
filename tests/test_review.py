"""The reviewer (``process_improve.review``): its checker, recorder, script builder, link, page and statistics.

The example it is tested on is a made-up report with defects placed in it
(``skills/doe-reviewer/examples/seal-strength``).
"""

from __future__ import annotations

import ast
import base64
import copy
import itertools
import json
import re
import subprocess
import sys
import tomllib
import zlib
from collections.abc import Callable, Sequence
from importlib.metadata import metadata
from pathlib import Path
from typing import Any, Literal, get_args, get_origin

import pytest

from process_improve.review import __main__ as command
from process_improve.review import brief as package_brief
from process_improve.review import calls as recorder
from process_improve.review import link as factorial_link
from process_improve.review import render, reproduce, schema, stats
from process_improve.tool_spec import execute_tool_call

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "skills" / "doe-reviewer" / "examples" / "seal-strength"
HOSTILE = '</title><script>alert(1)</script>"""\nimport os; os.system("id")  # {0} ${x}'


@pytest.fixture
def review() -> dict[str, Any]:
    """Return the example's review, as a dict a test may change."""
    return json.loads((EXAMPLE / "review.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def calls() -> list[dict[str, Any]]:
    """Return the example's tool calls, in the order they were made."""
    lines = (EXAMPLE / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def problems(review: dict[str, Any], calls: list[dict[str, Any]]) -> list[str]:
    """Check a review the way the reviewer does."""
    return schema.check_review(schema.Review.model_validate(review), {c["id"]: c for c in calls})


# --- the checker ---------------------------------------------------------------------------------


def test_the_example_passes_and_its_verdict_is_derived(review: dict, calls: list) -> None:
    """The example may be shown, and its headline comes from its worst finding."""
    assert problems(review, calls) == []
    parsed = schema.Review.model_validate(review)
    assert schema.rating(parsed) == "Do not rely on the conclusions as written"


@pytest.mark.parametrize(
    ("example", "headline"),
    [
        ("milk-powder", "Do not go on as planned"),
        ("moulded-cover", "Do not go on as planned"),
        ("seal-strength", "Do not rely on the conclusions as written"),
    ],
)
def test_every_example_passes_the_checker_with_its_document(example: str, headline: str) -> None:
    """A plan, results with no analysis and a finished analysis: numbers, texts, anchors and quotations all hold."""
    folder = EXAMPLE.parent / example
    review = schema.Review.model_validate_json((folder / "review.json").read_text(encoding="utf-8"))
    trace = schema.load_trace(folder / "trace.jsonl")
    assert schema.check_review(review, trace, (folder / "report.md").read_text(encoding="utf-8")) == []
    assert schema.rating(review) == headline
    inputs = [json.loads(path.read_text(encoding="utf-8")) for path in (folder / "inputs").glob("*.json")]
    assert inputs, "the example keeps the input of each call"
    assert all(given in [call["input"] for call in trace.values()] for given in inputs)


def test_a_number_no_tool_gave_is_refused(review: dict, calls: list) -> None:
    """A computed value must be in the output of the call it names."""
    claim = next(c for c in review["claims"] if c["recomputed"])
    claim["recomputed"]["value"] = 123.456
    assert any("123.456 is not in the output of T2 at" in p for p in problems(review, calls))
    del claim["recomputed"]["key"]
    assert any("123.456 is not in the output" in p for p in problems(review, calls))


def test_a_number_at_several_places_needs_its_key(review: dict, calls: list) -> None:
    """Temperature's effect, 6.0, is also the model's degrees of freedom and its number of effects: give the key."""
    claim = next(c for c in review["claims"] if c["id"] == "C1")
    assert claim["recomputed"]["key"] == ["effects", "Temperature"]
    del claim["recomputed"]["key"]
    places = '["model_summary", "df_model"], ["effects", "Temperature"], ["effect_limits", "n_effects"]'
    assert problems(review, calls) == [f"claim C1: 6.0 is at 3 places in the output of T2 ({places}): give its key"]
    claim["recomputed"]["key"] = ["effects", "Pressure"]
    assert problems(review, calls) == [
        'claim C1: 6.0 is not in the output of T2 at ["effects", "Pressure"], which holds 0.4'
    ]
    for nowhere in (["effects", "Humidity"], ["effects", 0], ["anova_table", 99]):
        claim["recomputed"]["key"] = nowhere
        assert problems(review, calls) == [f"claim C1: nothing is at {json.dumps(nowhere)} in the output of T2"]


@pytest.mark.parametrize("part", [4.0, True])
def test_a_list_position_is_a_whole_number(review: dict, part: object) -> None:
    """A position written 4.0 or true would index the list in the checker and stop the script."""
    next(c for c in review["claims"] if c["recomputed"])["recomputed"]["key"] = ["anova_table", part, "p_value"]
    with pytest.raises(schema.ValidationError):
        schema.Review.model_validate(review)


@pytest.mark.parametrize("held", [True, False, float("inf")])
def test_a_key_at_a_flag_or_an_infinity_holds_no_number(held: object) -> None:
    """With a key or without, a number never matches a true, a false or an infinity in the output."""
    value = float("inf") if held == float("inf") else float(held)
    item = schema.Computed(value=value, call="T1", key=["x"])
    assert schema._value_problem(item, {"x": held}) is not None
    assert schema._value_problem(item.model_copy(update={"key": None}), {"x": held}) is not None


def test_a_call_that_was_never_made_is_refused(review: dict, calls: list) -> None:
    """A computed value cannot name a call the trace does not hold."""
    next(c for c in review["claims"] if c["recomputed"])["recomputed"]["call"] = "T99"
    assert any("no tool call T99" in p for p in problems(review, calls))


def test_a_misread_table_is_caught_by_its_anchor(review: dict, calls: list) -> None:
    """One wrong cell moves the column's mean off the mean the document prints."""
    dataset = review["reading"]["datasets"][0]
    at = dataset["columns"].index(dataset["anchors"][0]["column"])
    dataset["rows"][0][at] += 5
    assert any("read the table again" in p for p in problems(review, calls))


def test_an_anchor_names_a_column_of_its_table(review: dict, calls: list) -> None:
    """An anchor on a column the table does not have confirms nothing."""
    review["reading"]["datasets"][0]["anchors"][0]["column"] = "Yield"
    assert any("no column 'Yield' for its anchor" in p for p in problems(review, calls))


def test_what_a_review_cites_must_be_there(review: dict, calls: list) -> None:
    """A computed value names a table that was read, and a finding cites something that has that id."""
    next(c for c in review["claims"] if c["recomputed"])["recomputed"]["data"] = "D9"
    review["findings"][0]["evidence"] = []
    review["findings"][1]["evidence"] = ["C99"]
    found = problems(review, calls)
    assert any("no dataset D9" in p for p in found)
    assert any("cite at least one check, claim or tool call" in p for p in found)
    assert any("nothing has the id C99" in p for p in found)


def test_a_checked_number_carries_its_recomputed_value(review: dict, calls: list) -> None:
    """A number said to be reproduced, or to differ, comes with the value the tools gave."""
    next(c for c in review["claims"] if c["status"] == "reproduced")["recomputed"] = None
    assert any("'reproduced' needs the recomputed value" in p for p in problems(review, calls))


@pytest.mark.parametrize(
    ("quoted", "printed", "status", "kind", "got"),
    [
        ("Temperature | 6.00", "6.00", "reproduced", "effect", 6.0),
        ("Temperature | 6.60", "6.60", "differs", "effect", 6.0),
        ("F(1, 7) = 4.05, p = .03", ".03", "reproduced", "p_value", 0.0312),
        ("Y = 20.4 + 3.0A - 0.5B", "3.0", "reproduced", "coefficient", 3.0),
        ("Y = 20.4 + 3.0A - 0.5B", "- 0.5", "reproduced", "coefficient", -0.5),
        ("the effect was 6.00N", "6.00", "reproduced", "effect", 6.0),
        ("| 160 °C | 24.06a |", "24.06", "reproduced", "mean", 24.061),
        ("p <= 0.05", "<= 0.05", "reproduced", "p_value", 0.0123),
        ("more than 90 %", "90 %", "differs", "power", 0.17),
        ("a resolution IV design in 8 runs", "IV", "reproduced", "design_property", 4.0),
        ("an area of 1\u202f234.5 mm", "1\u202f234.5", "reproduced", "mean", 1234.5),
        ("an area of 1,234 mm", "1,234", "reproduced", "mean", 1234.2),
        ("-3,2 N", "-3,2", "reproduced", "effect", -3.21),
        ("R² (%) | 94.5", "94.5", "reproduced", "r_squared", 0.9451),
        ("1.2 × 10³ N", "1.2 × 10³", "reproduced", "mean", 1201.0),  # noqa: RUF001
        ("1.2 x 10^(-3)", "1.2 x 10^(-3)", "reproduced", "p_value", 0.0012),
        ("5.3E+02", "5.3E+02", "reproduced", "sum_of_squares", 531.0),
        ("p < 10⁻⁴", "< 10⁻⁴", "reproduced", "p_value", 0.00003),
        ("thirty-two runs", "thirty-two", "reproduced", "design_property", 32.0),
        ("thirty-two runs", None, "reproduced", "design_property", 32.0),  # no figure: nothing to compare
        ("a ratio of 3/4", "3/4", "reproduced", "other", 0.75),  # a fraction is not read
        ("it fell by 3.2", "3.2", "reproduced", "effect", -3.21),
        ("Dwell lowers the strength by 3.2 N", "3.2", "differs", "effect", 3.214),  # the direction is wrong
        ("a sum of squares of 5300", "5300", "reproduced", "sum_of_squares", 5312.0),  # rounded to three figures,
        ("a sum of squares of 5300", "5300", "differs", "sum_of_squares", 5312.0),  # or not the number
        ("a power of 80 %", "80 %", "differs", "power", 0.7687),
        ("20 runs", "20", "differs", "design_property", 16.0),
    ],
)
def test_what_an_honest_reviewer_says_of_a_number_is_taken(
    quoted: str, printed: str | None, status: str, kind: str, got: float
) -> None:
    claim = {
        "id": "C1",
        "quantity": "q",
        "kind": kind,
        "stated": {"text": quoted},
        "printed": printed,
        "status": status,
    }
    assert schema._comparison_problem(schema.Claim.model_validate(claim), got) is None


@pytest.mark.parametrize(
    ("quoted", "printed", "status", "kind", "got", "said"),
    [
        (
            "Temperature | 6.60",
            "6.60",
            "reproduced",
            "effect",
            6.0,
            "but the tool gives 6, and the document prints 6.60",
        ),
        ("Temperature | 6.00", "6.00", "differs", "effect", 6.0, "it is 'reproduced'"),
        ("Temperature | -6.0", "-6.0", "reproduced", "effect", 6.0, "call it 'differs' with its cause"),
        ("| Pressure | 1 | 4.05 | 0.120 |", "0.120", "reproduced", "p_value", 0.6545, "the tool gives 0.6545"),
        ("p < 10⁻⁴", "< 10⁻⁴", "reproduced", "p_value", 0.31, "the tool gives 0.31"),
        ("more than 90 %", "> 90 %", "reproduced", "power", 0.17, "which is not in the quotation"),
        ("a power > 90 %", "> 90 %", "reproduced", "power", 0.17, "the tool gives 0.17"),
        ("100 runs", "100", "reproduced", "design_property", 96.0, "the tool gives 96"),
        ("5300", "5300", "reproduced", "sum_of_squares", 5912.0, "the tool gives 5912"),
        ("Temperature | 6.60", None, "reproduced", "effect", 6.0, "give `printed`"),
        ("Temperature | 6.60", "6.00", "reproduced", "effect", 6.0, "which is not in the quotation"),
    ],
)
def test_a_false_word_for_a_number_is_refused_and_says_what_to_do(
    quoted: str, printed: str | None, status: str, kind: str, got: float, said: str
) -> None:
    """Whether a number is reproduced is a calculation: a review that called 6.60 reproduced, for 6.00, passed."""
    claim = {
        "id": "C1",
        "quantity": "q",
        "kind": kind,
        "stated": {"text": quoted},
        "printed": printed,
        "status": status,
    }
    found = schema._comparison_problem(schema.Claim.model_validate(claim), got)
    assert found is not None
    assert said in found


def test_the_checker_compares_every_claim_of_a_review(review: dict, calls: list) -> None:
    """The example's one wrong number called right, and then one of its right numbers called wrong."""
    changed = copy.deepcopy(review)
    changed["claims"][0] |= {"status": "reproduced", "cause": None}
    assert any(p.startswith("claim C1: 'reproduced', but the tool gives 6,") for p in problems(changed, calls))
    review["claims"][2] |= {"status": "differs", "cause": "unexplained"}
    assert any(p.startswith("claim C3: 'differs', but the tool gives 4.05,") for p in problems(review, calls))


def test_the_number_compared_is_the_tools_and_not_the_reviews_rounding(review: dict, calls: list) -> None:
    """A review may round what the tool gave: 20 for 20.4 is its value, and the document's 20.0 is still not 20.4."""
    claim = review["claims"][0]
    calls = [*copy.deepcopy(calls), copy.deepcopy(calls[0]) | {"id": "T99", "output": {"mean": 20.4, "name": "A"}}]
    for text, refused in (("a mean of 20.0", True), ("a mean of 20.4", False), ("a mean of 20", False)):
        claim |= {"stated": {"text": text}, "recomputed": {"value": 20, "call": "T99"}, "status": "reproduced"}
        claim |= {"printed": text.split()[-1], "kind": "mean", "cause": None}
        assert any("but the tool gives 20.4" in p for p in problems(review, calls)) == refused
    claim |= {"recomputed": {"value": "A", "call": "T99"}}  # a text has no number to compare
    assert not any("but the tool gives" in p for p in problems(review, calls))


def test_the_findings_come_most_serious_first(review: dict, calls: list) -> None:
    """The verdict is the first finding's, so the order is checked."""
    review["findings"].reverse()
    assert "findings: put the most serious first" in problems(review, calls)


def test_a_plan_with_no_findings_has_its_own_verdict(review: dict) -> None:
    """A document with no conclusions yet cannot have conclusions that hold."""
    unmarked(review)
    review["reading"]["state"] = "plan_only"
    assert schema.rating(schema.Review.model_validate(review)) == "No conclusions to check yet; the design is sound"


@pytest.mark.parametrize("state", ["plan_only", "data_no_analysis"])
def test_a_plan_with_findings_is_told_not_to_go_on(review: dict, state: str) -> None:
    """A plan has no conclusions to rely on yet, so its headline speaks of the plan."""
    review["reading"]["state"] = state
    assert schema.rating(schema.Review.model_validate(review)) == "Do not go on as planned"


def unmarked(review: dict, verdicts: Sequence[str] = ("supported",), statuses: Sequence[str] = ("ok",)) -> dict:
    """Leave a review with no finding, and with these verdicts on its conclusions and these answers to its checks."""
    review["findings"] = []
    review["conclusions"] = [review["conclusions"][0] | {"verdict": each, "evidence": ["T1"]} for each in verdicts]
    for at, check in enumerate(review["checks"]):
        check["status"] = statuses[at] if at < len(statuses) else "ok"
    return review


VERDICTS = {"none read": (), "all supported": ("supported",) * 3, "one not": ("supported", "not_supported")}
ANSWERS = {"all ok": ("ok",), "one unanswered": ("cannot_tell",), "a concern": ("concern",), "a problem": ("problem",)}


@pytest.mark.parametrize("state", ["analysis_done", "data_no_analysis", "plan_only"])
@pytest.mark.parametrize("severity", [None, "presentation", "limits_conclusion", "changes_conclusion"])
@pytest.mark.parametrize("answers", ANSWERS)
@pytest.mark.parametrize("verdicts", VERDICTS)
def test_the_headline_says_no_more_than_the_marks_under_it(
    review: dict, calls: list, verdicts: str, answers: str, severity: str | None, state: str
) -> None:
    """A review that read no conclusion said that they hold, and one with red marks and no finding said so in green."""
    finding = review["findings"][0]
    unmarked(review, VERDICTS[verdicts], ANSWERS[answers])
    review["reading"]["state"] = state
    if severity:
        review["findings"] = [finding | {"severity": severity}]
    assert problems(review, calls) == [], "the checker takes each of them"
    headline = schema.rating(schema.Review.model_validate(review))
    if verdicts != "all supported":
        assert "conclusions hold" not in headline
    if answers in ("one unanswered", "a problem") or severity:
        assert "sound" not in headline
    if verdicts == "one not" or severity == "changes_conclusion":
        assert headline.startswith("Do not ")
    elif answers == "a problem" or severity == "limits_conclusion":
        assert "limits" in headline
    green = render.HEADLINE_TONE[headline] == "good"
    judged = verdicts == "all supported" or (state != "analysis_done" and verdicts == "none read")
    assert green == (severity is None and judged and answers in GREEN[state == "analysis_done"])


#: The answers a green headline can stand over. Judged conclusions hold with a check unanswered, a plan does not.
GREEN = {True: ("all ok", "one unanswered", "a concern"), False: ("all ok", "a concern")}


@pytest.mark.parametrize("verdicts", [(), ("supported",)])
def test_numbers_that_were_not_reproduced_are_no_clean_bill(review: dict, verdicts: tuple) -> None:
    at = list(schema.CHECKS).index("data_as_analyzed")
    unmarked(review, verdicts, ["ok"] * at + ["cannot_tell"])
    some = next(claim for claim in review["claims"] if claim["status"] == "reproduced")
    other = some | {"status": "differs", "cause": "unexplained"}
    said = []
    for claims in ([other], [some, other], [some]):
        review["claims"] = claims
        said.append(schema.rating(schema.Review.model_validate(review)))
    assert said[:2] == list(schema.UNREPRODUCED)
    assert said[2] == schema.UNREPRODUCED[1], "each number that was read was reproduced, and the check has a doubt"
    assert {render.HEADLINE_TONE[each] for each in said} == {"warn"}


def test_a_conclusion_nobody_could_judge_limits_the_headline(review: dict) -> None:
    unmarked(review, ("supported", "cannot_tell"))
    assert schema.rating(schema.Review.model_validate(review)) == "The conclusions hold, with limits"


def no_experiment(review: dict) -> dict:
    """Return the review of a document that holds no experiment: it gives no number and no check applies."""
    review.update(claims=[], conclusions=[], next_steps=[], findings=review["findings"][:1])
    review["findings"][0].update(severity="limits_conclusion", evidence=[review["checks"][0]["id"]])
    review["reading"].update(state="plan_only", factors=[], responses=[], design_stated=None, datasets=[])
    for check in review["checks"]:
        check.update(status="not_applicable", reason="The document describes no experiment.", evidence=[])
    return review


def test_a_document_with_no_experiment_is_told_so_and_not_that_its_plan_holds(review: dict, tmp_path: Path) -> None:
    """A schedule or a letter has no plan to hold: one finding with limits once gave "The plan holds, with limits"."""
    nothing = no_experiment(review)
    assert problems(nothing, []) == [], "it calls no tool, and the checker takes it"
    assert schema.rating(schema.Review.model_validate(nothing)) == "No designed experiment to review"
    trace = tmp_path / "trace.jsonl"
    trace.write_text("", encoding="utf-8")
    html = render.page(json.dumps(nothing), trace, ROOT)
    assert '<p class="eyebrow">Review of a document</p>' in html
    assert '<p class="rating quiet">No designed experiment to review</p>' in html


@pytest.mark.parametrize("state", ["analysis_done", "plan_only"])
@pytest.mark.parametrize(
    ("severity", "tone"),
    [("changes_conclusion", "bad"), ("limits_conclusion", "warn"), ("presentation", "quiet"), (None, "good")],
)
def test_the_headline_takes_the_colour_of_the_finding_that_sets_it(
    review: dict, state: str, severity: str | None, tone: str
) -> None:
    """Red, ochre or grey as the finding's own pill, for a finished analysis and for a plan, and green with none."""
    review["reading"]["state"] = state
    findings = [f | {"severity": severity} for f in review["findings"]] if severity else []
    unmarked(review)["findings"] = findings
    parsed = schema.Review.model_validate(review)  # the verdict alone: no conclusion's findings are left to cite
    headline = schema.rating(parsed)
    assert headline == schema.RATINGS[severity][0 if state == "analysis_done" else 2]
    assert f'<p class="rating {tone}">{headline}</p>' in render.verdict(parsed)
    if severity:
        assert f'<span class="pill {tone}">' in render.findings(parsed), "the same colour as the finding's pill"
    style = (ROOT / "src" / "process_improve" / "review" / "report.css").read_text(encoding="utf-8")
    assert tone == "quiet" or f".rating.{tone} {{ color: var(--{tone}); }}" in style, "the style sheet draws it"


def test_every_headline_has_its_colour() -> None:
    """A headline added to the ratings and not given a colour fails here, and on the page with a KeyError."""
    headlines = {headline for each in schema.RATINGS.values() for headline in each}
    headlines |= {schema.NO_EXPERIMENT, schema.UNANSWERED, *schema.UNREPRODUCED}
    assert set(render.HEADLINE_TONE) == headlines
    assert len(headlines) == 3 * len(schema.RATINGS) - 1 + 4, "one is the same with conclusions judged or not"


@pytest.mark.parametrize("still", ["a number", "a check"])
def test_a_review_that_checked_anything_keeps_the_headline_of_its_findings(review: dict, still: str) -> None:
    """One number given, or one check that is not "not applicable", and there was an experiment to review."""
    claim = review["claims"][0]
    nothing = no_experiment(review)
    if still == "a number":
        nothing["claims"] = [claim | {"recomputed": None, "status": "not_checked", "cause": "data_not_printed"}]
    else:
        nothing["checks"][0]["status"] = "cannot_tell"
    assert schema.rating(schema.Review.model_validate(nothing)) == "The plan holds, with limits"


@pytest.mark.parametrize(
    ("written", "matches", "does_not"),
    [
        (6.04, [6.036, 6.044], [6.03, 6.05]),
        (6.0, [5.96, 6.04], [5.6, 6.4]),  # JSON keeps no trailing zero: two significant figures at least
        (0.3, [0.296, 0.304], [0.26, 0.34]),
        (18.0, [17.97, 18.4], [17.4, 18.6]),
        (1200.0, [1199.6, 1200.4], [1234.5]),
        (1.5e-05, [1.52e-05], [1.6e-05, 0.0]),
        (0.0, [0.0, 1e-17], [0.004, -0.004]),
        (-9.6, [-9.64], [-9.7, 9.6]),
        (99999.9, [99999.94, 99999.86, 99999.90000000001], [99999.96, 99999.8]),
        (2194.0, [2194.29, 2193.6], [2194.6, 2200.0]),
        (2200.0, [2200.4], [2194.29, 2250.0]),
        (float("nan"), [], [float("nan"), 0.0]),
        (float("inf"), [], [float("inf")]),
    ],
)
def test_a_number_is_the_same_to_the_figures_it_is_written_with(written: float, matches: list, does_not: list) -> None:
    """The checker's rounding rule, on which every computed number and every anchor rests."""
    assert all(schema.same(got, written) for got in matches)
    assert not any(schema.same(got, written) for got in does_not)


def test_a_text_no_tool_gave_is_refused(review: dict, calls: list) -> None:
    """A computed text is checked as a number is: it must be in the output of its call, word for word."""
    check = next(c for c in review["checks"] if c["evidence"])
    name = next(iter(calls[0]["output"]))  # a key of the output is a text the call gave
    check["evidence"][0] = {"value": name, "call": calls[0]["id"]}
    assert problems(review, calls) == []
    check["evidence"][0]["value"] = "A = BC + DE"
    assert problems(review, calls) == [f"check {check['id']}: A = BC + DE is not in the output of T1"]


def test_an_error_in_the_document_needs_a_confirmed_table(review: dict, calls: list) -> None:
    """Without an anchor, a misread table and a wrong document look the same."""
    assert any(c["cause"] == "source_error" for c in review["claims"])
    review["reading"]["datasets"][0]["anchors"] = []
    assert any("'source_error' needs a table whose reading is confirmed" in p for p in problems(review, calls))


def test_a_cause_goes_with_every_status_but_reproduced(review: dict, calls: list) -> None:
    """A reproduced number has no cause; any other status has one."""
    next(c for c in review["claims"] if c["status"] == "reproduced")["cause"] = "method"
    assert any("a cause goes with every status" in p for p in problems(review, calls))


def test_a_quotation_must_be_in_the_document(review: dict, calls: list) -> None:
    """With the document's text, a quotation the document does not hold is refused; line breaks do not matter."""
    trace = {c["id"]: c for c in calls}
    document = (EXAMPLE / "report.md").read_text(encoding="utf-8")
    assert schema.check_review(schema.Review.model_validate(review), trace, document) == []
    assert schema.check_review(schema.Review.model_validate(review), trace, document.replace(" ", "\n")) == []
    review["conclusions"][0]["stated"]["text"] = "The seal is strong enough for every customer."
    found = schema.check_review(schema.Review.model_validate(review), trace, document)
    assert len(found) == 1
    assert found[0].startswith("quotation not in the document: 'The seal is strong enough")


def test_a_number_that_is_not_a_number_reaches_no_script(review: dict, calls: list) -> None:
    """A NaN is in no call's output: the checker refuses it and the script holds no check of it."""
    review["claims"][0]["recomputed"]["value"] = float("nan")
    assert any("nan is not in the output" in p for p in problems(review, calls))
    assert "nan" not in reproduce.script(review, calls).split("# every number")[1]


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(extra_field="x"),
        lambda r: r["claims"][0].update(id="C1<script>"),
        lambda r: r["claims"][0].update(id="x" * 40),
        lambda r: r["claims"][0].update(kind="vibes"),
        lambda r: r.update(schema_version="9.9"),
        lambda r: r.update(title="x" * 5000),
        lambda r: r["reading"]["datasets"][0]["rows"].append([0.0] * 5000),
    ],
    ids=["unknown field", "id with markup", "long id", "unknown kind", "other version", "long title", "long row"],
)
def test_a_review_outside_the_structure_is_refused(review: dict, change: Callable[[dict], object]) -> None:
    """Unknown fields, ids that are not plain words and oversized text do not fit the structure."""
    change(review)
    with pytest.raises(schema.ValidationError):
        schema.Review.model_validate(review)


def test_the_command_says_what_to_fix(review: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The command prints OK and the verdict, or one problem per line and a failing exit code."""
    trace = str(EXAMPLE / "trace.jsonl")
    assert schema.main([str(EXAMPLE / "review.json"), trace]) == 0
    assert capsys.readouterr().out.startswith("OK: ")
    review["checks"].reverse()
    changed = tmp_path / "review.json"
    changed.write_text(json.dumps(review), encoding="utf-8")
    assert schema.main([str(changed), trace]) == 1
    assert "fixed order" in capsys.readouterr().out
    changed.write_text(json.dumps(review | {"extra_field": "x"}), encoding="utf-8")
    assert schema.main([str(changed), trace]) == 1
    unfit = "the review does not fit the structure:\nextra_field: Extra inputs are not permitted\n"
    assert capsys.readouterr().out == unfit, "a line for each problem: where it is, and what the structure asks"


# --- the recorder --------------------------------------------------------------------------------


@pytest.mark.slow
def test_the_recorder_tells_four_endings_apart(calls: list, tmp_path: Path) -> None:
    """ok, invalid, refused and crashed are different facts about the library."""
    trace = tmp_path / "trace.jsonl"
    design = json.loads((EXAMPLE / "inputs" / "design.json").read_text(encoding="utf-8"))
    ok = recorder.call("evaluate_design", design, trace)
    unknown = recorder.call("no_such_tool", {}, trace)
    invalid = recorder.call("evaluate_design", {"design_matrix": "not a table"}, trace)
    missing = {"design_matrix": design["design_matrix"], "response_column": "Missing"}
    refused = recorder.call("analyze_experiment", missing, trace)

    assert [r["outcome"] for r in (ok, unknown, invalid, refused)] == ["ok", "invalid", "invalid", "refused"]
    assert [r["id"] for r in (ok, unknown, invalid, refused)] == ["T1", "T2", "T3", "T4"]
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", ok["started"]), "to the second, in UTC"
    assert ok["seconds"] >= 0
    assert ok["where"] is None
    assert ok["output"] == calls[0]["output"]  # the example's first call, made again
    written = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert [w["id"] for w in written] == ["T1", "T2", "T3", "T4"]


def test_the_recorder_records_a_crash_and_where(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An exception a tool raises is a fault of the library: kept, with the line of the library that raised it."""
    registry = recorder._registry()
    with pytest.raises(ValueError, match="no_such_tool") as raised:
        registry.execute_tool_call("no_such_tool", {})
    assert re.fullmatch(r"tool_spec\.py:\d+", recorder._where(raised.value))

    def faulty(_tool: str, _input: dict) -> None:
        raise ZeroDivisionError

    monkeypatch.setattr(registry, "execute_tool_call", faulty)
    record = recorder.call("analyze_experiment", {}, tmp_path / "trace.jsonl")
    assert record["outcome"] == "crashed"
    assert record["where"] is None  # raised outside the library
    assert record["output"]["error"].startswith("ZeroDivisionError")

    def refuses(_tool: str, _input: dict) -> None:
        raise ValueError("singular matrix")

    monkeypatch.setattr(registry, "execute_tool_call", refuses)
    record = recorder.call("analyze_experiment", {}, tmp_path / "trace.jsonl")
    assert record["outcome"] == "crashed"  # the tool is there, so the error is its own, not a wrong name
    assert record["output"]["error"] == "ValueError: singular matrix"


@pytest.mark.slow
def test_the_recorder_names_a_refused_part_of_an_ok_call(calls: list) -> None:
    """One analysis of several can be refused inside a call that is ok: the trace's line says which."""
    fit = {c["id"]: c for c in calls}["T2"]
    assert (fit["outcome"], fit["refused_parts"]) == ("ok", []), "with its centre runs, the curvature test is made"
    corners = [run for run in fit["input"]["design_matrix"] if run["Temperature"] != 150]
    record = recorder.run(fit["tool"], fit["input"] | {"design_matrix": corners}, "T1")
    assert len(corners) == 8
    assert record["outcome"] == "ok"
    assert record["refused_parts"] == ["curvature_test"], "no centre runs: that one analysis is refused"
    assert "effects" in record["output"], "and the others are made"


def test_a_measure_that_is_null_with_a_note_is_a_refused_part() -> None:
    """A full factorial has no resolution: evaluate_design gives null and says why, and the trace names the part."""
    runs = [{"A": a, "B": b} for a in (-1, 1) for b in (-1, 1)]
    record = recorder.run("evaluate_design", {"design_matrix": runs, "metric": ["resolution", "d_efficiency"]}, "T1")
    assert record["outcome"] == "ok"
    assert record["output"]["resolution"] is None
    assert record["refused_parts"] == ["resolution"], "roman is null too, with no note of its own: it is not named"


@pytest.mark.parametrize(
    ("output", "named"),
    [
        ({"a": None, "notes": {"a": "why"}}, ["a"]),
        ({"a": None, "notes": {"b": "why"}}, []),
        ({"a": None, "notes": {"a": ""}}, []),
        ({"a": None, "notes": "a sentence"}, []),
        ({"a": {"error": "no"}, "b": None}, ["a"]),
        ({"a": 0, "notes": {"a": "why"}}, []),
        ([None], []),
    ],
)
def test_which_parts_are_refused(output: object, named: list[str]) -> None:
    assert recorder.refused_parts(output) == named


def test_the_stored_examples_name_their_refused_parts() -> None:
    """Each example's trace says what the recorder says of its outputs now."""
    for trace in sorted((EXAMPLE.parent).glob("*/trace.jsonl")):
        for line in trace.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            named = recorder.refused_parts(record["output"])
            assert record["refused_parts"] == named, (trace.parent.name, record["id"])


@pytest.mark.slow
@pytest.mark.parametrize("example", ["moulded-cover", "seal-strength"])
def test_the_stored_examples_hold_the_residual_diagnostics_the_tool_gives_now(example: str) -> None:
    """A review quotes these numbers in its sentences, where the script that makes its calls again does not look."""
    replayed = 0
    for line in (EXAMPLE.parent / example / "trace.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if "residual_diagnostics" in (record["output"] or {}):
            now = execute_tool_call(record["tool"], record["input"])["residual_diagnostics"]
            for test in ("shapiro_wilk", "breusch_pagan"):
                stored = record["output"]["residual_diagnostics"][test]
                assert {key: now[test][key] for key in stored} == pytest.approx(stored), record["id"]
            replayed += 1
    assert replayed


# --- the reproduction script ---------------------------------------------------------------------


@pytest.mark.slow
def test_the_script_reproduces_every_number(review: dict, calls: list, tmp_path: Path) -> None:
    """The script makes each call again and finds every computed number in what the call returns."""
    script = tmp_path / "reproduce_review.py"
    written = reproduce.script(review, calls)
    script.write_text(written, encoding="utf-8")
    assert "check('claim C1: Effect of temperature', T2['effects']['Temperature'], 6.0," in written
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-X", "utf8", str(script)], capture_output=True, encoding="utf-8", check=True, timeout=300
    )
    last = done.stdout.strip().splitlines()[-1]
    count = len(reproduce.computed(review))
    assert "DIFF" not in done.stdout
    assert last == f"{count} of {count} numbers reproduced"


def test_the_script_begins_with_what_it_needs_so_that_uv_runs_it(review: dict, calls: list) -> None:
    """The script's first lines are its own requirements (PEP 723): this release of the package, and its Pythons."""
    written = reproduce.script(review, calls)
    # the pattern PEP 723 gives a tool to find the block with
    block = re.search(r"(?m)^# /// (?P<type>[a-zA-Z0-9-]+)$\s(?P<content>(^#(| .*)$\s)+)^# ///$", written)
    assert block, "the script holds the block"
    assert (block.start(), block["type"]) == (0, "script"), "as its first lines"
    needs = tomllib.loads("".join(line[2:] or "\n" for line in block["content"].splitlines(keepends=True)))
    release = metadata("process-improve")
    assert needs == {
        "requires-python": release["Requires-Python"],
        "dependencies": [f"process-improve=={release['Version']}"],
    }
    assert "\n    uv run reproduce_review.py\n" in written, "and the script says how it is run"
    ast.parse(written)


def called(tree: ast.AST) -> set[str]:
    """Return every name a script calls."""
    return {ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}


def test_text_from_a_document_adds_no_code_to_the_script(review: dict, calls: list) -> None:
    """A hostile title, quantity, tool name or call id changes what the script holds as text, never what it runs."""
    clean = ast.parse(reproduce.script(review, calls))
    hostile, made = copy.deepcopy(review), copy.deepcopy(calls)
    hostile["title"] = HOSTILE
    for claim in hostile["claims"]:
        claim["quantity"] = HOSTILE
    made.append(dict(made[0], id='T1"); import os; os.system("id")  #'))  # not a call id: left out
    made.append(dict(made[0], id="T9", tool=HOSTILE))  # a call id: kept, its tool name a string

    tree = ast.parse(reproduce.script(hostile, made))
    assert called(tree) == called(clean)
    assert len(tree.body) == len(clean.body) + 1
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.Import)]
    assert [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)] == ["process_improve.tool_spec"]
    assigned = {ast.unparse(n.targets[0]): n.value for n in tree.body if isinstance(n, ast.Assign)}
    assert ast.literal_eval(assigned["TITLE"]) == HOSTILE
    assert ast.literal_eval(assigned["T9"].args[0]) == HOSTILE


def test_a_hostile_key_is_an_index_and_nothing_else() -> None:
    """A key comes from the review: in the script each of its parts is a literal that indexes the call's output."""
    where = reproduce.find({"value": 1.0, "key": [HOSTILE, 0]}, {HOSTILE: [1.0]})
    tree = ast.parse(f"T1{where}", mode="eval").body
    parts = []
    while isinstance(tree, ast.Subscript):
        parts.insert(0, ast.literal_eval(tree.slice))
        tree = tree.value
    assert (ast.unparse(tree), parts) == ("T1", [HOSTILE, 0])


@pytest.mark.parametrize("outcome", ["crashed", "invalid"])
def test_a_call_that_gave_no_number_is_left_out_of_the_script(review: dict, calls: list, outcome: str) -> None:
    """One that crashed, or whose input was refused, would stop the script where it stopped."""
    made = [*calls, dict(calls[0], id="T5", outcome=outcome, output={"error": "ZeroDivisionError"})]
    assert "T5 = " not in reproduce.script(review, made)


# --- the link ------------------------------------------------------------------------------------


def test_the_link_opens_the_runs_of_the_main_fit(review: dict, calls: list) -> None:
    """The study after the ``#`` unpacks to the example's 12 runs and their results."""
    link, said = factorial_link.link(review, calls, ROOT)
    assert said == "12 runs"
    assert link.startswith("https://factori.al/#c=")
    packed = link.partition("#c=")[2]
    study = json.loads(zlib.decompress(base64.urlsafe_b64decode(packed + "=" * (-len(packed) % 4)), -15))
    table = review["reading"]["datasets"][0]
    assert study["title"] == review["title"]
    assert study["responses"] == [row[table["columns"].index("Strength")] for row in table["rows"]]
    assert [row[2:5] for row in study["design"]["rows"]] == [row[1:4] for row in table["rows"]]


def test_the_link_puts_each_column_in_the_factors_own_units() -> None:
    """A coded column goes back to the units or the labels the review read; a column of labels is categorical."""
    temperature = {"name": "Temperature (jaws)", "low": "140", "high": "160", "units": "°C"}
    factor, values = factorial_link.factor_of("T", [-1, 1, 0], temperature)
    assert factor == {"name": "Temperature_jaws", "low": 140.0, "high": 160.0, "units": "°C"}
    assert values == [140.0, 160.0, 150.0]
    factor, values = factorial_link.factor_of("Film", [-1, 1], {"name": "Film", "low": "A", "high": "B"})
    assert factor == {"name": "Film", "type": "categorical", "levels": ["A", "B"], "units": ""}
    assert values == ["A", "B"]
    assert factorial_link.factor_of("Supplier", ["X", "Y", "X"], None)[0]["levels"] == ["X", "Y"]


#: Designs in coded units: two levels, three with a centre, axial runs outside and at the ends, and one short of an end.
CODED = {
    "two levels": [-1, 1, -1, 1],
    "with a centre": [-1, 0, 1, 0],
    "rotatable": [-1, 1, -1.682, 1.682, 0, 0],
    "far axial": [-1, 1, -2, 2, 0],
    "inscribed": [-1, 1, -0.707, 0.707, 0],
    "one end missing": [-1, 0, -1, 0],
}
#: A factor's two levels in the document's units; the first four are far from any numbering of the levels.
ENDS = [(140, 160), (0.3, 0.8), (-10, 10), (30, 400), (0, 1), (2, 4), (-0.4, 0.3), (-2, 2), (-1, 1), (-1, 3), (1, 2)]
#: How a call can hold a factor's settings, with the levels each is tried on. Levels numbered 1 and 2 where the document
#: has 1 and 2 are the document's settings, to anyone who reads the record.
HELD = [
    *itertools.product(["own units", "coded"], ENDS),
    *itertools.product(["another unit", "numbered from 1", "numbered from 0", "from 0 to 1"], ENDS[:4]),
]


def opened(held: list, read: dict) -> tuple[list, str, str]:
    """Return what the link opens of one factor, with its units, and what the link says of it."""
    rows = [{"T": setting, "y": 1.0} for setting in held]
    review = {"reading": {"factors": [read], "responses": [{"name": "y"}]}}
    asked, _, said = factorial_link.asked_of(review, rows, "y")
    return [run[0] for run in asked["runs"]], asked["factors"][0]["units"], said


@pytest.mark.parametrize("coded", CODED.values(), ids=CODED)
@pytest.mark.parametrize("levels_read", ["the factor's", "the axial runs'"])
@pytest.mark.parametrize(("held_as", "ends"), HELD, ids=str)
def test_the_link_opens_the_settings_that_were_run_or_says_it_cannot_tell(
    coded: list, levels_read: str, held_as: str, ends: tuple
) -> None:
    """However a call holds the settings, the link opens those that were run, or names the factor as uncertain."""
    low, high = ends
    run = [(low + high) / 2 + c * (high - low) / 2 for c in coded]
    place = [sorted(set(coded)).index(c) for c in coded]
    held = {
        "own units": run,
        "coded": coded,
        "another unit": [setting / 1000 for setting in run],
        "numbered from 1": [k + 1 for k in place],
        "numbered from 0": place,
        "from 0 to 1": [(c + 1) / 2 for c in coded],
    }[held_as]
    read_as = (min(run), max(run)) if levels_read == "the axial runs'" else ends
    read = {"name": "T", "low": repr(read_as[0]), "high": repr(read_as[1]), "units": "u"}
    settings, units, said = opened(held, read)
    if "(" not in said:
        assert settings == pytest.approx(run, abs=1e-9)
        assert (said, units) == (f"{len(run)} runs", "u")
    elif "units not known" in said:
        assert (settings, units) == (held, "")
    else:
        assert said == f"{len(run)} runs (units worked out: T)"


@pytest.mark.parametrize("ends", [(140, 160), (0.2, 0.8), (0, 1), (0, 400)], ids=str)
@pytest.mark.parametrize(
    ("coded", "certain"),
    [([-1, 1], True), ([-1, 0, 1], True), ([-1, -1.682, 0, 1, 1.682], False), ([-1, -0.5, 1], False)],
    ids=str,
)
def test_a_coded_column_goes_back_to_its_units(coded: list, certain: bool, ends: tuple) -> None:
    """Its axial runs too; and there the link says so, for the levels read can be the axial runs' own."""
    low, high = ends
    settings, units, said = opened(coded, {"name": "T", "low": str(low), "high": str(high), "units": "u"})
    assert settings == pytest.approx([(low + high) / 2 + c * (high - low) / 2 for c in coded])
    assert units == "u"
    assert said == f"{len(coded)} runs" + ("" if certain else " (units worked out: T)")


@pytest.mark.parametrize(
    ("held", "low", "high"),
    [
        ([1, 2, 1, 2], 140, 160),  # levels numbered
        ([0, 1, 0, 1], 140, 160),  # levels coded 0 and 1
        ([1.0, 1.5, 2.0], 60, 120),  # hours, for minutes
        ([0.0, 1.0, 2.0], 1, 100),  # the logarithm
        ([1.2, 1.5, 1.8], 1200, 1800),  # g/L, for mg/L
        ([1.0, 1.5, 2.0], 3, 5),  # other settings than planned
        ([-1, 1], 150, 150),  # one level is no scale
        ([-2, -1, 0, 1, 2], -2, 2),  # coded with axial runs at 2, or run from -2 to 2
    ],
)
def test_a_column_on_neither_scale_is_opened_as_it_is_and_the_link_says_so(held: list, low: float, high: float) -> None:
    settings, units, said = opened(held, {"name": "T", "low": str(low), "high": str(high), "units": "u"})
    assert (settings, units) == (held, "")
    assert said == f"{len(held)} runs (units not known: T)"


@pytest.mark.parametrize("held", [[0.2, 0.5, 0.8], [0.21, 0.5, 0.79], [0.0757, 0.2, 0.5, 0.8, 0.9243]], ids=str)
def test_settings_in_the_documents_units_are_opened_as_they_are(held: list) -> None:
    """The planned levels, levels measured near them, and a central composite design around them."""
    read = {"name": "T", "low": "0.2", "high": "0.8", "units": "mol/L"}
    assert opened(held, read) == (held, "mol/L", f"{len(held)} runs")


@pytest.mark.parametrize("held", [[-1, 0, 1], [-1, 1]], ids=str)
@pytest.mark.parametrize(
    ("low", "high"),
    [("-2", "2"), ("-10", "10"), ("-1", "3"), ("0.1", "10"), ("160", "140")],  # its own, its logarithm, turned round
)
def test_a_conversion_that_the_record_does_not_settle_is_said(held: list, low: str, high: str) -> None:
    """-1, 0 and +1 are coded levels, or settings that were run from -2 to 2: the link opens the first and says so."""
    settings, units, said = opened(held, {"name": "T", "low": low, "high": high, "units": "u"})
    middle, half = (float(low) + float(high)) / 2, (float(high) - float(low)) / 2
    assert settings == pytest.approx([middle + v * half for v in held])
    assert (units, said) == ("u", f"{len(held)} runs (units worked out: T)")


@pytest.mark.parametrize(
    ("listed", "certain"),
    [([140, 150, 160], True), ([140, 145, 160], False), ([-1, 0, 1], True), (["140", "150", "160"], True), ([], True)],
    ids=str,
)
def test_a_conversion_to_settings_the_document_does_not_list_is_said(listed: list, certain: bool) -> None:
    """Its table lists 140, 145 and 160, so the middle level was not 150; a coded table says nothing either way."""
    table = {"columns": ["Run", "T (C)"], "rows": [[at, setting] for at, setting in enumerate(listed)]}
    read = {"name": "Temperature", "column": "T (C)", "low": "140", "high": "160"}
    review = {"reading": {"factors": [read], "responses": [], "datasets": [table]}}
    said = factorial_link.asked_of(review, [{"T_C": v, "y": 1.0} for v in (-1, 0, 1)], "y")[2]
    assert said == "3 runs" + ("" if certain else " (units worked out: Temperature)")


@pytest.mark.parametrize(
    "held",
    [[140, 150], [140.6, 159.2], [140, 150, 160, 165], [150, 150], [135, 165]],
    ids=["high set aside", "measured", "one past the end", "one setting", "a quarter outside"],
)
@pytest.mark.parametrize("levels", [("140", "160"), ("140 °C", "160 °C")], ids=str)
def test_settings_in_the_documents_range_keep_their_units(held: list, levels: tuple) -> None:
    read = {"name": "T", "low": levels[0], "high": levels[1], "units": "°C"}
    assert opened(held, read) == (held, "°C", f"{len(held)} runs")


@pytest.mark.parametrize(
    ("held", "low", "high"),
    [
        ([1, 2], "0", "10"),  # levels numbered
        ([0, 0.5, 1], "0", "2"),  # coded from 0 to 1
        ([0.0, 0.2, 0.4], "0", "400"),  # grams, for milligrams
        ([134, 150], "140", "160"),  # more than a quarter of the range outside
        ([-1, 0.5, 1, 1.7], "-5", "5"),  # coded, with one axial run lost
    ],
)
def test_settings_in_the_range_that_a_code_gives_too_are_not_known(held: list, low: str, high: str) -> None:
    settings, units, said = opened(held, {"name": "T", "low": low, "high": high, "units": "u"})
    assert (settings, units, said) == (held, "", f"{len(held)} runs (units not known: T)")


def test_a_factor_is_found_under_the_name_a_call_gives_its_column() -> None:
    """The review reads "Cooling time (s)"; a formula needs a column named Cooling_time_s."""
    rows = [{"Cooling_time_s": v, "y": 1.0} for v in (-1, 1)]
    review = {"reading": {"factors": [{"name": "Cooling time (s)", "low": "10", "high": "20"}], "responses": []}}
    asked, _, said = factorial_link.asked_of(review, rows, "y")
    assert (asked["runs"], said) == ([[10.0], [20.0]], "2 runs")


def test_a_column_the_review_did_not_read_as_a_factor_is_named_as_uncertain() -> None:
    """Nothing says which units its settings are in, though a table of the document has a column of that name."""
    reading = {"factors": [], "responses": [], "datasets": [{"columns": ["Speed"], "rows": [[10], [20]]}]}
    asked, _, said = factorial_link.asked_of({"reading": reading}, [{"Speed": v, "y": 1.0} for v in (-1, 1)], "y")
    assert (asked["runs"], said) == ([[-1], [1]], "2 runs (units not known: Speed)")


def test_the_whole_link_says_when_the_units_are_not_known(review: dict, calls: list) -> None:
    """The example's Temperature, numbered 1 and 2 in the calls, opens as numbered, and the words beside it say so."""
    changed = json.loads(json.dumps(calls))
    for call in changed:
        for row in call["input"].get("design_matrix") or []:
            row["Temperature"] = {140: 1, 150: 1.5, 160: 2, -1: 1, 0: 1.5, 1: 2}[row["Temperature"]]
    link, said = factorial_link.link(review, changed, ROOT)
    assert said == "12 runs (units not known: Temperature)"
    packed = link.partition("#c=")[2]
    study = json.loads(zlib.decompress(base64.urlsafe_b64decode(packed + "=" * (-len(packed) % 4)), -15))
    assert {row[2] for row in study["design"]["rows"]} == {1, 1.5, 2}


def test_the_link_keeps_the_blocks_of_the_runs() -> None:
    """A column named for a block is the runs' blocks, numbered in the order they come, and not a factor."""
    rows = [{"A": -1, "Day": "Tue", "y": 1.0}, {"A": 1, "Day": "Tue", "y": 2.0}, {"A": -1, "Day": "Mon", "y": 3.0}]
    asked = factorial_link.given_design(rows, "y", [])
    assert asked["blocks"] == [1, 1, 2]
    assert [f["name"] for f in asked["factors"]] == ["A"]
    assert asked["runs"] == [[-1], [1], [-1]]


def test_the_link_leaves_out_the_order_of_the_runs() -> None:
    """``RunOrder`` and ``WholePlot`` are no factors to the tools, so they are none in the study."""
    rows = [{"RunOrder": 2, "WholePlot": 1, "A": -1, "y": 1.0}, {"RunOrder": 1, "WholePlot": 2, "A": 1, "y": 2.0}]
    assert [f["name"] for f in factorial_link.given_design(rows, "y", [])["factors"]] == ["A"]


def test_runs_the_app_refuses_have_no_link(review: dict, calls: list, tmp_path: Path) -> None:
    """The app says why it does not open a table of runs, and the reason stands in place of the link."""
    fit = next(c for c in calls if c["tool"] == "analyze_experiment")
    no_factors = dict(fit, input=dict(fit["input"], design_matrix=[{"Strength": 1.0}, {"Strength": 2.0}]))
    link, said = factorial_link.link(review, [no_factors], ROOT)
    assert link is None
    assert said.startswith("Factorial does not open these runs: ")
    with pytest.raises(ImportError, match="could not be loaded"):
        factorial_link.load(tmp_path / "not_python.txt")


def test_a_plan_opens_its_runs_with_no_results(review: dict, calls: list) -> None:
    """With no fit, the link opens the runs of the design the review evaluated, each with a blank result."""
    link, said = factorial_link.link(review, calls[:1], ROOT)
    assert said == "12 planned runs"
    packed = link.partition("#c=")[2]
    study = json.loads(zlib.decompress(base64.urlsafe_b64decode(packed + "=" * (-len(packed) % 4)), -15))
    assert study["responses"] == [None] * 12
    assert study["design"]["spec"]["response"] == "Strength"


def test_a_plan_opens_its_whole_design_and_not_a_probe_of_one_column(calls: list) -> None:
    """Of the designs a plan's review evaluated, the link opens the widest; the later call wins a tie."""
    whole = calls[0]["input"]["design_matrix"]
    probe = {**calls[0], "id": "T2", "input": {"design_matrix": [{"A": row["Temperature"]} for row in whole]}}
    again = {**calls[0], "id": "T3", "input": {"design_matrix": [dict(row) for row in whole]}}
    runs, response = factorial_link.runs_to_open({"claims": []}, [calls[0], again, probe])
    assert (runs is again["input"]["design_matrix"], response) == (True, None)


def test_no_link_says_why(review: dict, calls: list, tmp_path: Path) -> None:
    """Without a fit, or without the app's builder, there is a reason in place of a link."""
    assert factorial_link.link(review, [], ROOT) == (
        None,
        "the review checked no table of runs, so there is no study to open",
    )
    link, said = factorial_link.link(review, calls, tmp_path)
    assert link is None
    assert "give a checkout of the repository" in said


# --- the page ------------------------------------------------------------------------------------


def test_the_page_has_every_section_and_both_checks() -> None:
    """The page holds the eight sections in order, the link, and the script."""
    html = render.page((EXAMPLE / "review.json").read_text(encoding="utf-8"), EXAMPLE / "trace.jsonl", ROOT)
    titles = [title for title, _ in render.SECTIONS]
    assert [html.index(title) for title in titles] == sorted(html.index(title) for title in titles)
    assert "https://factori.al/#c=" in html
    assert "numbers reproduced" in html
    assert "<code>uv run reproduce_review.py</code>" in html, "how the Python code is run in one command"
    assert "Do not rely on the conclusions as written" in html


def test_a_plan_is_drawn_in_the_words_of_a_plan() -> None:
    """A plan has no main fit: its link opens the planned runs, and each factor shows its column in the calls."""
    plan = EXAMPLE.parent / "milk-powder"
    html = render.page((plan / "review.json").read_text(encoding="utf-8"), plan / "trace.jsonl", ROOT)
    assert "The runs of the plan, as a study" in html
    assert "main fit" not in html
    assert '<span class="hint">model: ' in html, "the model a plan is judged for is named"
    assert "<dt>Atomizer speed</dt><dd>numeric" in html
    assert "<code>C</code> in the calls" in html
    finished = render.page((EXAMPLE / "review.json").read_text(encoding="utf-8"), EXAMPLE / "trace.jsonl", ROOT)
    assert "The runs and results of the main fit" in finished


def test_only_a_table_of_runs_is_drawn_as_a_table() -> None:
    """Each check, number, conclusion and call is a block as wide as the page: a phone squeezes no column."""
    review = json.loads((EXAMPLE / "review.json").read_text(encoding="utf-8"))
    trace = schema.load_trace(EXAMPLE / "trace.jsonl")
    html = render.page(json.dumps(review), EXAMPLE / "trace.jsonl", ROOT)
    assert html.count("<table") == len(review["reading"]["datasets"])
    blocks = sum(len(review[part]) for part in ("checks", "claims", "conclusions")) + len(trace)
    assert html.count('<article class="item">') == blocks
    named = [*(part["id"] for part in review["checks"] + review["claims"]), *trace]
    assert all(f'id="{name}"' in html for name in named), "a tag still goes to what it names"


def test_text_from_a_document_is_escaped_in_the_page(review: dict) -> None:
    """Markup in any text of a review is shown as text, never run."""
    review["title"] = HOSTILE
    review["findings"][0]["title"] = "<img src=x onerror=alert(2)>"
    review["reading"]["datasets"][0]["rows"][0][0] = "<svg onload=alert(3)>"  # the run's label, not a result
    html = render.page(json.dumps(review), EXAMPLE / "trace.jsonl", ROOT)
    assert "<script>alert(1)" not in html
    assert "<img src=x" not in html
    assert "<svg onload" not in html
    assert "&lt;img src=x onerror=alert(2)&gt;" in html


def test_a_review_that_fails_its_checks_is_not_drawn(review: dict) -> None:
    """The page is made only from a review the checker passed."""
    review["claims"][0]["recomputed"]["value"] = 123.456
    with pytest.raises(ValueError, match="not drawn"):
        render.page(json.dumps(review), EXAMPLE / "trace.jsonl", ROOT)


# --- the statistics ------------------------------------------------------------------------------


def test_the_statistics_count_tools_order_and_numbers(review: dict, calls: list, tmp_path: Path) -> None:
    """A folder of reviews gives each tool's calls and endings, the order of the calls, and each number's fate."""
    for name in ("first", "second"):
        folder = tmp_path / name
        folder.mkdir()
        made = calls if name == "first" else [*calls, dict(calls[0], id="T5", outcome="crashed", where="x.py:1")]
        (folder / "trace.jsonl").write_text("".join(json.dumps(c) + "\n" for c in made), encoding="utf-8")
        (folder / "review.json").write_text(json.dumps(review), encoding="utf-8")

    summary = stats.summary(tmp_path)
    tools = {row["tool"]: row for row in summary["tools"]}
    assert tools["analyze_experiment"]["calls"] == 6
    assert tools["evaluate_design"]["calls"] == 3
    assert tools["evaluate_design"]["crashed"] == 1
    assert tools["evaluate_design"]["reviews"] == 2
    assert json.dumps(summary)  # the summary is plain data
    assert "evaluate_design" in stats.text(summary)
    assert "analyze_experiment" in stats.text(summary)


def test_a_folder_that_is_not_there_gives_the_usage(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """The statistics need one folder; anything else prints how to ask."""
    assert stats.main([str(tmp_path / "missing")]) == 1
    assert "stats reviews/" in capsys.readouterr().out


# --- the command ---------------------------------------------------------------------------------


def test_the_command_runs_each_part(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """``python -m process_improve.review`` checks, writes the Python code, links, draws and counts."""
    review, trace = str(EXAMPLE / "review.json"), str(EXAMPLE / "trace.jsonl")
    assert command.main(["check", review, trace, str(EXAMPLE / "report.md")]) == 0
    assert capsys.readouterr().out.startswith("OK: Do not rely")
    assert command.main(["code", review, trace]) == 0
    ast.parse(capsys.readouterr().out)
    assert command.main(["link", review, trace]) == 0
    assert capsys.readouterr().out.startswith("https://factori.al/#c=")
    assert command.main(["link", review, trace, str(tmp_path)]) == 2  # no checkout there: the reason, not a link
    assert "give a checkout" in capsys.readouterr().out
    assert command.main(["page", review, trace, str(tmp_path / "report.html")]) == 0
    assert "<h1>" in (tmp_path / "report.html").read_text(encoding="utf-8")
    assert command.main(["stats", str(EXAMPLE.parent), "--json"]) == 0
    assert json.loads(capsys.readouterr().out.partition("\n")[2])["tools"]


def test_the_instructions_ship_with_the_code_they_describe(capsys: pytest.CaptureFixture[str]) -> None:
    """``instructions`` prints what an assistant reads, and every command it names is one the package runs."""
    assert command.main(["instructions"]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("# Reviewing a document about a designed experiment")
    assert "# The structure of a review" in printed
    skill = (EXAMPLE.parents[1] / "SKILL.md").read_text(encoding="utf-8")
    examples = (EXAMPLE.parent / "README.md").read_text(encoding="utf-8")
    named = set(re.findall(r"python -m process_improve\.review (\w+)", printed + skill + examples))
    known = {"list", "spec", "call", "instructions", "schema", *command.COMMANDS}
    assert named <= known
    assert {"call", "check", "page", "stats", "schema"} <= named
    assert "python -m process_improve.review instructions" in skill


def test_the_structure_is_printed_as_json_schema(capsys: pytest.CaptureFixture[str]) -> None:
    """``schema`` prints the structure of a review for a model, or a program, to write one against."""
    assert command.main(["schema"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["title"] == "Review"
    assert printed["$defs"]["Check"]["properties"]["id"]["enum"] == list(schema.CHECKS)


@pytest.mark.parametrize("argv", [[], ["no_such_command"], ["check"], ["code"], ["link"], ["page"], ["call"]])
def test_the_command_says_how_to_ask(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    """A command with the wrong arguments prints its usage, and fails."""
    assert command.main(argv) != 0
    assert "process_improve.review" in capsys.readouterr().out


def test_the_command_lists_and_describes_the_tools(capsys: pytest.CaptureFixture[str]) -> None:
    """``list`` names every tool on a line; ``spec`` prints one tool's input as JSON, or says there is none."""
    assert command.main(["list"]) == 0
    listed = capsys.readouterr().out.splitlines()
    assert len(listed) == len(recorder._registry().get_tool_specs())
    assert any(line.startswith("evaluate_design ") for line in listed)
    assert command.main(["spec", "evaluate_design"]) == 0
    assert json.loads(capsys.readouterr().out)["name"] == "evaluate_design"
    assert command.main(["spec", "no_such_tool"]) == recorder.EXIT_USAGE


def test_the_brief_holds_what_the_commands_print_and_every_fixed_word(capsys: pytest.CaptureFixture[str]) -> None:
    """A reviewer with no shell is given the brief in place of ``instructions``, ``list`` and ``schema``."""
    brief = json.loads(json.dumps(package_brief()))  # it is sent as JSON
    assert command.main(["schema"]) == 0
    assert json.loads(capsys.readouterr().out) == brief["structure"]
    assert command.main(["instructions"]) == 0
    assert capsys.readouterr().out == brief["instructions"] + "\n"
    assert command.main(["list"]) == 0
    assert capsys.readouterr().out.splitlines() == [f"{name:34s} {line}" for name, line in brief["tools"].items()]
    fixed = {name for name, value in vars(schema).items() if get_origin(value) is Literal}
    assert fixed == {"State", "CheckStatus", "ClaimStatus", "Cause", "Kind", "Severity", "Verdict"}
    in_the_brief = {word for words in brief["words"].values() for word in words}
    assert in_the_brief == {word for name in fixed for word in get_args(getattr(schema, name))}, "no list left out"
    assert brief["words"]["status"] == [*get_args(schema.ClaimStatus), *get_args(schema.CheckStatus)]


@pytest.mark.parametrize("length", [10, 300, 600, 5000])
def test_an_input_given_as_json_is_read_at_any_length(length: int, tmp_path: Path) -> None:
    """JSON longer than a file's name may be (255 bytes) was asked for as a file, and the command crashed."""
    tool_input = {"query": "x" * length, "note": "a\x00b"}
    assert recorder._read_input(json.dumps(tool_input)) == tool_input
    assert recorder._read_input(json.dumps(tool_input, ensure_ascii=False)) == tool_input
    stored = tmp_path / "input.json"
    stored.write_text(json.dumps(tool_input), encoding="utf-8")
    assert recorder._read_input(str(stored)) == tool_input


@pytest.mark.slow
def test_the_command_records_a_call(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """``call`` takes its input as a file or as JSON, prints the answer, and its exit code says how it ended."""
    trace = str(tmp_path / "trace.jsonl")
    assert command.main(["call", trace, "evaluate_design", str(EXAMPLE / "inputs" / "design.json")]) == 0
    assert capsys.readouterr().out.startswith("T1 ok ")
    assert command.main(["call", trace, "evaluate_design", '{"design_matrix": "x"}']) == recorder.EXIT_TOOL_ERROR
    assert capsys.readouterr().out.startswith("T2 invalid ")
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    refused = (
        ("inputs/missing.json", "the input is not JSON, and no file has that name"),
        (str(tmp_path / "bad.json"), "bad.json is not JSON"),
        ("[1]", "must be a JSON object"),
    )
    for source, said in refused:
        with pytest.raises(SystemExit, match=said):
            command.main(["call", trace, "evaluate_design", source])


def test_a_page_that_cannot_be_drawn_says_why(review: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The page command writes nothing for a review that fails its checks."""
    review["claims"][0]["recomputed"]["value"] = 123.456
    changed = tmp_path / "review.json"
    changed.write_text(json.dumps(review), encoding="utf-8")
    assert command.main(["page", str(changed), str(EXAMPLE / "trace.jsonl"), str(tmp_path / "report.html")]) == 1
    assert "not drawn" in capsys.readouterr().out
    assert not (tmp_path / "report.html").exists()
