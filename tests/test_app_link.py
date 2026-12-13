"""A link that opens a study's brief in Factorial, the browser app: what it carries, and what it refuses.

The page that reads the link is tested in ``tests/web/js/campaign.test.mjs`` and, with this module's own links, in
``tests/web/e2e/test_brief_link.py``.
"""

from __future__ import annotations

import base64
import json
import zlib

import pytest

from process_improve.experiments.app_link import BRIEF_FORMAT, BRIEF_KEY, SITE, brief_link, packed
from process_improve.experiments.factor import Factor
from process_improve.review.link import pack
from process_improve.tool_spec import execute_tool_call, get_tool_specs

FACTORS = [
    {"name": "Temperature", "low": 120, "high": 150, "units": "degC"},
    {"name": "Pressure", "low": 1, "high": 5, "units": "bar"},
    {"name": "Catalyst", "type": "categorical", "levels": ["A", "B"]},
]
RESPONSES = [{"name": "Yield of product", "units": "%", "goal": "maximize"}]
LIMIT = "Temperature + 10*Pressure <= 190"


def unpacked(link: str) -> dict:
    """Read a link back as the page does: URL-safe base64 with its padding cut, then raw deflate, then JSON."""
    text = link.split("#", 1)[1].split("=", 1)[1]
    return json.loads(zlib.decompress(base64.urlsafe_b64decode(text + "=" * (-len(text) % 4)), -15))


def test_the_link_carries_the_brief_after_the_hash_and_nothing_else():
    link = brief_link(FACTORS, RESPONSES, [LIMIT], "interactions")
    assert link.startswith(f"{SITE}{BRIEF_KEY}")
    assert "?" not in link, "nothing a server would receive"
    assert unpacked(link) == {
        "brief": BRIEF_FORMAT,
        "factors": [
            {"name": "Temperature", "low": 120.0, "high": 150.0, "units": "degC"},
            {"name": "Pressure", "low": 1.0, "high": 5.0, "units": "bar"},
            {"name": "Catalyst", "type": "categorical", "levels": ["A", "B"]},
        ],
        "responses": [{"name": "Yield of product", "units": "%", "goal": "maximize"}],
        "constraints": [LIMIT],
        "aim": "interactions",
    }


def test_a_brief_of_factors_and_a_response_s_name_is_enough():
    brief = unpacked(brief_link([Factor(name="T", low=1, high=2)], ["Purity"]))
    assert brief["responses"] == [{"name": "Purity", "units": "", "goal": "learn"}]
    assert "constraints" not in brief
    assert "aim" not in brief


def test_a_target_goes_with_its_goal_and_a_level_is_written_as_its_label():
    factors = [*FACTORS[:2], {"name": "Lot", "type": "categorical", "levels": [1, 2, 3]}]
    brief = unpacked(brief_link(factors, [{"name": "Cost", "goal": "target", "target": 12}]))
    assert brief["responses"] == [{"name": "Cost", "units": "", "goal": "target", "target": 12.0}]
    assert brief["factors"][2]["levels"] == ["1", "2", "3"]


def test_the_link_is_short_enough_to_paste():
    """A brief has no runs, so even the most factors the app takes make a link a chat keeps whole."""
    many = [{"name": f"Factor_{i}", "low": 0, "high": 10 + i, "units": "mm"} for i in range(40)]
    assert len(brief_link(FACTORS, RESPONSES, [LIMIT], "interactions")) < 400
    assert len(brief_link(many, RESPONSES)) < 2000


def test_the_review_s_link_packs_a_study_the_same_way():
    assert pack({"v": 1}) == f"{SITE}#c={packed({'v': 1})}"


@pytest.mark.parametrize(
    ("changed", "said"),
    [
        ({"factors": []}, "1 to 40 factors"),
        ({"factors": [{"name": f"x{i}", "low": 0, "high": 1} for i in range(41)]}, "1 to 40 factors"),
        ({"factors": [{"name": "Jacket temperature", "low": 1, "high": 2}]}, "letters, digits and _"),
        ({"factors": [{"name": "class", "low": 1, "high": 2}]}, "no Python keyword"),
        ({"factors": [FACTORS[0], FACTORS[0]]}, "Two factors cannot share a name"),
        ({"factors": [{"name": "T", "low": 2, "high": 1}]}, "must be less than"),
        ({"factors": [{"name": "A", "type": "mixture", "low": 0, "high": 1}]}, "does not yet carry a mixture"),
        ({"factors": [{"name": "C", "type": "categorical", "levels": list("abcdefghi")}]}, "2 to 8 levels"),
        ({"factors": [{"name": "C", "type": "categorical", "levels": ["a", "a"]}]}, "must be distinct"),
        ({"factors": [{"name": "C", "type": "categorical", "levels": [1, "1.0"]}]}, "read as the same number"),
        ({"factors": [{"name": "C", "type": "categorical", "levels": ["0x10", 16]}]}, "read as the same number"),
        ({"factors": [{"name": "C", "type": "categorical", "levels": ["A", "A "]}]}, "two of its levels are alike"),
        ({"factors": [{"name": "C", "type": "categorical", "levels": [" ", "B"]}]}, "none blank"),
        ({"factors": [{"name": "C", "type": "categorical", "levels": ["a", "b" * 65]}]}, "at most 64 characters"),
        ({"factors": [{"name": "C", "type": "categorical", "levels": ["a", "\U0001f600" * 33]}]}, "at most 64"),
        ({"factors": [{"name": "C", "type": "categorical", "levels": ["a\tb", "c"]}]}, "one line"),
        ({"factors": [{"name": "T", "low": 1, "high": 2, "units": "u" * 33}]}, "at most 32 characters"),
        ({"factors": [{"name": "T", "low": 1, "high": 2, "unit": "degC"}]}, "it has no 'unit'"),
        ({"factors": [{"name": "T", "low": 1, "high": 2, "hard_limits": True}]}, "it has no 'hard_limits'"),
        ({"factors": [Factor(name="T", low=1, high=2, hard_limits=True)]}, "carries no hard limits"),
        ({"factors": [Factor(name="T", low=0, high=2, min_when_used=1.5)]}, "carries no hard limits"),
        ({"factors": [{"name": f"x{i}", "low": 0, "high": 1} for i in range(13)], "aim": "quadratic"}, "Past 12"),
        ({"factors": [FACTORS[0]], "constraints": ["Temperature <= 140"]}, "alone narrows its range"),
        ({"responses": []}, "1 to 5 responses"),
        ({"responses": ["a", "b", "c", "d", "e", "f"]}, "1 to 5 responses"),
        ({"responses": [{"name": ""}]}, "has no name"),
        ({"responses": ["Yield", "yield"]}, "Two responses cannot share a name"),
        ({"responses": ["\U0001f600" * 33]}, "at most 64 characters"),
        ({"responses": [{"name": "y", "goal": "target", "target": float("nan")}]}, "a finite number"),
        ({"responses": [{"name": "y", "goal": "target", "target": "inf"}]}, "a finite number"),
        ({"responses": [{"name": "y", "goal": "best"}]}, "its goal is one of"),
        ({"responses": [{"name": "y", "goal": "target"}]}, "give a target with the goal 'target'"),
        ({"responses": [{"name": "y", "goal": "maximize", "target": 3}]}, "and with no other goal"),
        ({"responses": [{"name": "y", "weight": 2}]}, "it has no 'weight'"),
        ({"constraints": ["Flow <= 3"]}, "Unknown name 'Flow'"),
        ({"constraints": ["Temperature + <= 3"]}, "not a valid expression"),
        ({"constraints": ["Temperature + Pressure <= 100"]}, "No setting in the factors' ranges meets every limit"),
        ({"constraints": [LIMIT] * 9}, "at most 8 limits"),
        ({"constraints": [" "]}, "none blank"),
        ({"constraints": ["Temperature\t+ 10*Pressure <= 190"]}, "one line"),
        ({"constraints": ["T" * 501]}, "at most 500 characters"),
        ({"aim": "everything"}, "The aim is one of"),
    ],
)
def test_a_brief_the_app_s_form_cannot_hold_is_refused(changed, said):
    brief = {"factors": FACTORS, "responses": RESPONSES, **changed}
    with pytest.raises(ValueError, match=said):
        brief_link(**brief)


class TestTheTool:
    def test_its_spec_takes_no_key_it_does_not_name(self):
        (spec,) = get_tool_specs(names=["open_in_factorial"])
        assert spec["input_schema"]["additionalProperties"] is False
        assert spec["input_schema"]["required"] == ["factors", "responses"]

    def test_it_returns_the_link_and_says_what_it_opens(self):
        asked = {"factors": FACTORS, "responses": RESPONSES, "constraints": [LIMIT], "aim": "interactions"}
        out = execute_tool_call("open_in_factorial", asked)
        assert out["link"] == brief_link(FACTORS, RESPONSES, [LIMIT], "interactions")
        assert out["opens"] == (
            "A study to check, with 3 factors, 1 response and 1 limit. "
            "Factorial makes the design in the reader's browser."
        )

    def test_a_brief_with_no_limit_says_so_in_fewer_words(self):
        out = execute_tool_call("open_in_factorial", {"factors": FACTORS[:1], "responses": [{"name": "y"}]})
        assert out["opens"].startswith("A study to check, with 1 factor and 1 response.")

    def test_a_brief_the_form_cannot_hold_comes_back_as_an_error_to_put_right(self):
        out = execute_tool_call(
            "open_in_factorial",
            {"factors": [{"name": "Jacket temperature", "low": 1, "high": 2}], "responses": RESPONSES},
        )
        assert set(out) == {"error"}
        assert "letters, digits and _" in out["error"]

    @pytest.mark.parametrize(
        ("changed", "said"),
        [
            ({"factors": [{"name": "T", "low": 1, "high": 2, "hard_limits": True}]}, "it has no 'hard_limits'"),
            ({"responses": [{"name": "y", "goal": "target", "target": "nan"}]}, "a finite number"),
            ({"responses": [{"name": "y", "goal": "target", "target": 1e400}]}, "a finite number"),
        ],
    )
    def test_what_a_link_cannot_carry_is_an_error_not_dropped(self, changed, said):
        out = execute_tool_call("open_in_factorial", {"factors": FACTORS, "responses": RESPONSES, **changed})
        assert set(out) == {"error"}
        assert said in out["error"]
