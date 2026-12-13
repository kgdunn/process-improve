# (c) Kevin Dunn, 2010-2026. MIT License.
"""Links that open in Factorial (https://factori.al/), the package's browser app.

What a link opens is packed after the ``#``, which a browser sends to no server. Two kinds exist, and
``web/campaign.js`` reads both: a study with its design (``STUDY_KEY``), and a brief (``BRIEF_KEY``). A
brief is what a study will measure and change, with no design made: the app puts it in its form, the
reader checks each line, and the app makes the design in the reader's browser.
"""

from __future__ import annotations

import base64
import json
import keyword
import math
import re
import zlib
from collections.abc import Sequence
from typing import Any

from process_improve.experiments.factor import Factor, FactorType
from process_improve.experiments.region import DesignRegion

SITE = "https://factori.al/"
#: What comes before a packed study in a link, and before a packed brief.
STUDY_KEY = "#c="
BRIEF_KEY = "#b="
#: The format of the brief this module writes. The app refuses a later format than it reads.
BRIEF_FORMAT = 1

#: The most the app's form holds, as ``web/bootstrap.py`` has them: ``tests/web/page/test_parity.py`` keeps
#: the two in step.
MAX_FACTORS = 40
MAX_LEVELS = 8
MAX_RESPONSES = 5
MAX_CONSTRAINTS = 8
#: The most characters of a name or a level, of the units, and of a limit on the settings.
LABEL_MOST = 64
UNITS_MOST = 32
EXPRESSION_MOST = 500
#: What the reader can want of a response, and what a study can aim to learn.
GOALS = ("maximize", "minimize", "target", "learn")
AIMS = ("main_effects", "interactions", "main_quadratic", "quadratic")
#: Past this many factors the app plans for the main effects alone (``web/logic.js`` MAX_INTERACTION_FACTORS).
MAX_INTERACTION_FACTORS = 12
#: What a link carries of a factor.
FACTOR_FIELDS = ("name", "type", "low", "high", "units", "levels")
#: A control character, which no line of the app's form holds (``web/campaign.js`` CONTROL).
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
#: A level the page reads as a number, as JavaScript's ``Number`` does (``web/logic.js`` levelKey).
_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?|[+-]?Infinity|0[xX][0-9a-fA-F]+|0[oO][0-7]+|0[bB][01]+")


def packed(data: dict[str, Any]) -> str:
    """Pack data as the app's links carry it: JSON, raw deflate, then URL-safe base64 with its padding cut."""
    packer = zlib.compressobj(9, zlib.DEFLATED, -15)  # as the page's CompressionStream("deflate-raw")
    deflated = packer.compress(json.dumps(data, separators=(",", ":")).encode()) + packer.flush()
    return base64.urlsafe_b64encode(deflated).rstrip(b"=").decode()


def _line(text: str, most: int, what: str) -> str:
    """Return text as one line of the app's form holds it, counted as the page counts: an emoji is two."""
    if _CONTROL.search(text) or len(text.encode("utf-16-le")) // 2 > most:
        msg = f"{what} is one line of at most {most} characters."
        raise ValueError(msg)
    return text


def _level_key(level: str) -> object:
    """Return what the page tells a level by: its value, when the page reads it as a number."""
    if not _NUMBER.fullmatch(level):
        return level
    return int(level, 0) if level[:1] == "0" and level[1:2].isalpha() else float(level)


def _as_factor(factor: Factor | dict[str, Any]) -> Factor:
    """Return a factor, refusing a field that a link does not carry rather than dropping it."""
    if isinstance(factor, dict) and (unknown := sorted(set(factor) - set(FACTOR_FIELDS))):
        msg = f"Factor {factor.get('name')!r}: a link carries {', '.join(FACTOR_FIELDS)}; it has no {unknown[0]!r}."
        raise ValueError(msg)
    f = factor if isinstance(factor, Factor) else Factor(**factor)
    if f.hard_limits or f.min_when_used is not None or (f.levels and f.type == FactorType.continuous):
        msg = f"Factor {f.name!r}: a link carries no hard limits, smallest setting or levels of a continuous factor."
        raise ValueError(msg)
    return f


def _factor(f: Factor) -> dict[str, Any]:
    """Return one factor as the app's form takes it, refusing what the form cannot hold."""
    if not f.name.isidentifier() or keyword.iskeyword(f.name) or len(f.name) > LABEL_MOST:
        msg = (
            f"Factor {f.name!r}: the app names a column of the run sheet after each factor, so a name is at most "
            f"{LABEL_MOST} letters, digits and _, does not start with a digit, and is no Python keyword."
        )
        raise ValueError(msg)
    if f.type == FactorType.mixture:
        # shortcut: a mixture's components are not packed, as the app keeps a mixture's design with its brief;
        # pack them when an assistant plans a mixture study.
        msg = f"Factor {f.name!r} is a mixture component: a link does not yet carry a mixture study."
        raise ValueError(msg)
    if f.type == FactorType.categorical:
        levels = [_line(str(level).strip(), LABEL_MOST, f"Factor {f.name!r}: a level") for level in f.levels or []]
        if not 2 <= len(levels) <= MAX_LEVELS or not all(levels):
            msg = f"Factor {f.name!r}: the app takes 2 to {MAX_LEVELS} levels, none blank; it has {len(levels)}."
            raise ValueError(msg)
        if len({_level_key(level) for level in levels}) < len(levels):
            msg = f"Factor {f.name!r}: two of its levels are alike, or read as the same number."
            raise ValueError(msg)
        return {"name": f.name, "type": "categorical", "levels": levels}
    _line(f.units, UNITS_MOST, f"Factor {f.name!r}: its units")
    return {"name": f.name, "low": f.low, "high": f.high, "units": f.units}


def _response(response: str | dict[str, Any]) -> dict[str, Any]:
    """Return one response as the app's form takes it: its name in the reader's words, its units and its goal."""
    r = {"name": response} if isinstance(response, str) else dict(response)
    if unknown := sorted(set(r) - {"name", "units", "goal", "target"}):
        msg = f"A response has a name, units, a goal and a target; it has no {unknown[0]!r}."
        raise ValueError(msg)
    name, units, goal = str(r.get("name") or "").strip(), str(r.get("units") or ""), r.get("goal") or "learn"
    if not name:
        msg = "A response has no name."
        raise ValueError(msg)
    _line(name, LABEL_MOST, f"Response {name[:20]!r}: its name")
    _line(units, UNITS_MOST, f"Response {name!r}: its units")
    if goal not in GOALS:
        msg = f"Response {name!r}: its goal is one of {', '.join(GOALS)}; got {goal!r}."
        raise ValueError(msg)
    target = r.get("target")
    if (goal == "target") != (target is not None):
        msg = f"Response {name!r}: give a target with the goal 'target', and with no other goal."
        raise ValueError(msg)
    out: dict[str, Any] = {"name": name, "units": units, "goal": goal}
    if target is not None:
        out["target"] = float(target)
        if not math.isfinite(out["target"]):  # JSON has no NaN, and the page reads none
            msg = f"Response {name!r}: its target is a finite number; got {target!r}."
            raise ValueError(msg)
    return out


def _limits(constraints: Sequence[str], factors: list[Factor]) -> list[str]:
    """Return the limits on the settings, refusing those the app refuses."""
    limits = [_line(text, EXPRESSION_MOST, "A limit on the settings") for text in constraints]
    if len(limits) > MAX_CONSTRAINTS or not all(text.strip() for text in limits):
        msg = f"The app takes at most {MAX_CONSTRAINTS} limits on the settings, none blank."
        raise ValueError(msg)
    if limits and len(factors) == 1:  # as the app refuses it: the optimal designs, which keep to limits, take two
        msg = f"A limit on {factors[0].name} alone narrows its range: set its low and high to the settings you can run."
        raise ValueError(msg)
    # A limit is over the continuous factors, and holds at every level of a categorical one beside them.
    if limits and DesignRegion([f for f in factors if f.type != FactorType.categorical], limits).is_empty():
        msg = "No setting in the factors' ranges meets every limit: loosen a limit, or widen a range."
        raise ValueError(msg)
    return limits


def brief_link(
    factors: Sequence[Factor | dict[str, Any]],
    responses: Sequence[str | dict[str, Any]],
    constraints: Sequence[str] | None = None,
    aim: str | None = None,
    site: str = SITE,
) -> str:
    """Return a link that opens a study's brief in Factorial, the package's browser app.

    The brief is what a study will measure and change, with no design made. The app puts it in its
    form; the reader checks each line and the app makes the design there, in the reader's browser.
    The brief is packed after the ``#`` of the link, which a browser sends to no server.

    Parameters
    ----------
    factors : sequence of Factor or dict
        The factors to change: 1 to 40, continuous (``name``, ``low``, ``high``, ``units``) or
        categorical (``name``, ``levels``, 2 to 8 of them). A name is letters, digits and ``_``.
    responses : sequence of str or dict
        What is measured on each run: 1 to 5, each its name in the reader's words, or a dict with
        ``name``, ``units``, ``goal`` (``"maximize"``, ``"minimize"``, ``"target"`` or ``"learn"``, the
        default) and, for the goal ``"target"``, the ``target`` value.
    constraints : sequence of str, optional
        Limits on the settings, at most 8, each an expression in the factors' own units over the
        continuous factors, such as ``"3*T + 5*D <= 600"``.
    aim : str, optional
        What the study is to learn: ``"main_effects"``, ``"interactions"``, ``"main_quadratic"`` (main
        effects and curvature) or ``"quadratic"`` (all of them). The app picks one when none is given.
    site : str, default "https://factori.al/"
        The address of the app.

    Returns
    -------
    str
        The link.

    Raises
    ------
    ValueError
        If the app's form cannot hold the brief: too many factors, a name it cannot use, a limit that
        names no factor, or limits that no setting meets.

    Examples
    --------
    >>> from process_improve.experiments.app_link import brief_link
    >>> link = brief_link(
    ...     factors=[
    ...         {"name": "Temperature", "low": 120, "high": 150, "units": "degC"},
    ...         {"name": "Catalyst", "type": "categorical", "levels": ["A", "B"]},
    ...     ],
    ...     responses=[{"name": "Yield", "units": "%", "goal": "maximize"}],
    ... )
    >>> link.startswith("https://factori.al/#b=")
    True
    """
    if not 1 <= len(factors) <= MAX_FACTORS:
        msg = f"The app takes 1 to {MAX_FACTORS} factors; the brief has {len(factors)}."
        raise ValueError(msg)
    if not 1 <= len(responses) <= MAX_RESPONSES:
        msg = f"The app takes 1 to {MAX_RESPONSES} responses; the brief has {len(responses)}."
        raise ValueError(msg)
    if aim is not None and aim not in AIMS:
        msg = f"The aim is one of {', '.join(AIMS)}; got {aim!r}."
        raise ValueError(msg)
    if aim not in {None, "main_effects"} and len(factors) > MAX_INTERACTION_FACTORS:
        msg = f"Past {MAX_INTERACTION_FACTORS} factors the app plans for main effects alone: give that aim, or none."
        raise ValueError(msg)
    asked = [_as_factor(f) for f in factors]
    brief: dict[str, Any] = {
        "brief": BRIEF_FORMAT,
        "factors": [_factor(f) for f in asked],
        "responses": [_response(r) for r in responses],
    }
    names = [f.name for f in asked]
    if len(set(names)) < len(names):
        msg = "Two factors cannot share a name."
        raise ValueError(msg)
    said = [r["name"].lower() for r in brief["responses"]]
    if len(set(said)) < len(said):
        msg = "Two responses cannot share a name, in capitals or not."
        raise ValueError(msg)
    if limits := _limits(constraints or [], asked):
        brief["constraints"] = limits
    if aim is not None:
        brief["aim"] = aim
    return f"{site}{BRIEF_KEY}{packed(brief)}"
