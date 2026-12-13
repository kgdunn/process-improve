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


def packed(data: dict[str, Any]) -> str:
    """Pack data as the app's links carry it: JSON, raw deflate, then URL-safe base64 with its padding cut."""
    packer = zlib.compressobj(9, zlib.DEFLATED, -15)  # as the page's CompressionStream("deflate-raw")
    deflated = packer.compress(json.dumps(data, separators=(",", ":")).encode()) + packer.flush()
    return base64.urlsafe_b64encode(deflated).rstrip(b"=").decode()


def _factor(factor: Factor | dict[str, Any]) -> dict[str, Any]:
    """Return one factor as the app's form takes it, refusing what the form cannot hold."""
    f = factor if isinstance(factor, Factor) else Factor(**factor)
    if not f.name.isidentifier() or keyword.iskeyword(f.name) or len(f.name) > LABEL_MOST:
        msg = (
            f"Factor {f.name!r}: the app names a column of the run sheet after each factor, so a name is at most "
            f"{LABEL_MOST} letters, digits and _, starts with a letter, and is no Python keyword."
        )
        raise ValueError(msg)
    if f.type == FactorType.mixture:
        # shortcut: a mixture's components are not packed, as the app keeps a mixture's design with its brief;
        # pack them when an assistant plans a mixture study.
        msg = f"Factor {f.name!r} is a mixture component: a link does not yet carry a mixture study."
        raise ValueError(msg)
    if f.type == FactorType.categorical:
        levels = [str(level) for level in f.levels or []]
        if not 2 <= len(set(levels)) == len(levels) <= MAX_LEVELS:
            msg = f"Factor {f.name!r}: the app takes 2 to {MAX_LEVELS} levels, each once; it has {len(levels)}."
            raise ValueError(msg)
        if long := next((level for level in levels if not 0 < len(level) <= LABEL_MOST), None):
            msg = f"Factor {f.name!r}: the level {long[:20]!r} is blank or longer than {LABEL_MOST} characters."
            raise ValueError(msg)
        return {"name": f.name, "type": "categorical", "levels": levels}
    if len(f.units) > UNITS_MOST:
        msg = f"Factor {f.name!r}: its units are longer than {UNITS_MOST} characters."
        raise ValueError(msg)
    return {"name": f.name, "low": f.low, "high": f.high, "units": f.units}


def _response(response: str | dict[str, Any]) -> dict[str, Any]:
    """Return one response as the app's form takes it: its name in the reader's words, its units and its goal."""
    r = {"name": response} if isinstance(response, str) else dict(response)
    if unknown := sorted(set(r) - {"name", "units", "goal", "target"}):
        msg = f"A response has a name, units, a goal and a target; it has no {unknown[0]!r}."
        raise ValueError(msg)
    name, units, goal = str(r.get("name") or "").strip(), str(r.get("units") or ""), r.get("goal") or "learn"
    if not 0 < len(name) <= LABEL_MOST or len(units) > UNITS_MOST:
        msg = f"Response {name[:20]!r}: give it a name of at most {LABEL_MOST} characters, and units of {UNITS_MOST}."
        raise ValueError(msg)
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
    return out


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
    limits = list(constraints or [])
    if len(limits) > MAX_CONSTRAINTS or any(not 0 < len(text) <= EXPRESSION_MOST for text in limits):
        msg = f"The app takes at most {MAX_CONSTRAINTS} limits on the settings, each 1 to {EXPRESSION_MOST} characters."
        raise ValueError(msg)
    if aim is not None and aim not in AIMS:
        msg = f"The aim is one of {', '.join(AIMS)}; got {aim!r}."
        raise ValueError(msg)
    asked = [f if isinstance(f, Factor) else Factor(**f) for f in factors]
    brief: dict[str, Any] = {
        "brief": BRIEF_FORMAT,
        "factors": [_factor(f) for f in asked],
        "responses": [_response(r) for r in responses],
    }
    names = [f.name for f in asked]
    if len(set(names)) < len(names):
        msg = "Two factors cannot share a name."
        raise ValueError(msg)
    if limits:
        # A limit is over the continuous factors, and holds at every level of a categorical one beside them.
        region = DesignRegion([f for f in asked if f.type != FactorType.categorical], limits)
        if region.is_empty():
            msg = "No setting in the factors' ranges meets every limit: loosen a limit, or widen a range."
            raise ValueError(msg)
        brief["constraints"] = limits
    if aim is not None:
        brief["aim"] = aim
    return f"{site}{BRIEF_KEY}{packed(brief)}"
