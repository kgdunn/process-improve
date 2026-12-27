"""The agent skill ``skills/doe-designer`` says what its own commands return.

The skill is read by an assistant that cannot read the code, so a number or a list that the
tools no longer return becomes a wrong report. These tests read the numbers and the lists out
of the skill's Markdown and compare them with the tools, called through the registry as the
skill's ``scripts/doe_tool.py`` calls them.
"""

from __future__ import annotations

import csv
import importlib.util
import inspect
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.experiments.analysis import _ANALYSIS_REGISTRY, analyze_experiment
from process_improve.tool_spec import discover_tools, execute_tool_call, get_tool_specs

SKILL = Path(__file__).resolve().parents[1] / "skills" / "doe-designer"
EXAMPLES = SKILL / "examples"
CHAIN = "Temperature:Catalyst + Time:Stir + Pressure:Solvent"

pytestmark = pytest.mark.integration


def _text(*parts: str) -> str:
    return SKILL.joinpath(*parts).read_text(encoding="utf-8")


def _flat(text: str) -> str:
    """Join the lines of ``text``, without the marks of a quoted block, so a sentence is on one line."""
    return " ".join(re.sub(r"^> ?", "", text, flags=re.MULTILINE).split())


def _runs(name: str) -> list[dict[str, float]]:
    with (EXAMPLES / name).open(encoding="utf-8", newline="") as handle:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(handle)]


def _call(tool: str, payload: dict) -> dict:
    discover_tools()
    result = execute_tool_call(tool, payload)
    assert "error" not in result, result
    return result


def _script(name: str):
    """Load one of the skill's scripts from its path."""
    spec = importlib.util.spec_from_file_location(f"skill_{name}", SKILL / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _agrees(quoted: str, value: float) -> bool:
    """Whether ``quoted`` is ``value``, rounded to the decimals that the text prints."""
    decimals = len(quoted.partition(".")[2])
    return abs(float(quoted) - value) <= 0.5 * 10**-decimals * (1 + 1e-6)


# ---------------------------------------------------------------------------
# The worked example
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def example() -> str:
    return _text("references", "worked-example.md")


@pytest.fixture(scope="module")
def strategy() -> dict:
    return _call("recommend_strategy", json.loads(_text("examples", "strategy_spec.json")))


@pytest.fixture(scope="module")
def analysis() -> dict:
    payload = {
        "design_matrix": _runs("screen_results.csv"),
        "response_column": "Yield",
        "model": "interactions",
        "analysis_type": ["effects", "lenth_method", "residual_diagnostics"],
    }
    return _call("analyze_experiment", payload)


def test_the_example_quotes_the_strategy_the_tool_returns(example, strategy):
    rows = re.findall(r"^\| (\d)\. (\w+)[^|]*\|([^|]*)\| (\d+) \|", example, flags=re.MULTILINE)
    stages = strategy["stages"]
    assert [(int(number), name, int(runs)) for number, name, _, runs in rows] == [
        (stage["stage_number"], stage["stage_name"], stage["estimated_runs"]) for stage in stages
    ]
    centers = [re.search(r"(\d+) center points", design) for _, _, design, _ in rows]
    assert [int(found[1]) if found else None for found in centers] == [
        stage["design_params"].get("n_center_points") for stage in stages
    ]
    replicates = re.search(r"(\d+) replicates at the optimum", rows[2][2])
    assert int(replicates[1]) == stages[2]["design_params"]["n_replicates"]
    totals = re.search(r"needs (\d+) runs \(`minimum_total_runs`\) or (\d+) \(`total_estimated_runs`\)", _flat(example))
    assert [int(total) for total in totals.groups()] == [
        strategy["minimum_total_runs"],
        strategy["total_estimated_runs"],
    ]
    rules = {rule["condition"]: rule["action"] for rule in stages[0]["transition_rules"]}
    assert rules["Curvature detected via center points"] == "proceed_to_optimization"
    assert "curvature detected at the center points means proceed to optimization" in _flat(example)


def test_the_example_generates_the_design_it_describes(example):
    made = _call("generate_design", json.loads(_text("examples", "design_spec.json")))
    said = re.search(r"Returned (\d+) runs, (\d+) factors, declared resolution (\d+)", _flat(example))
    assert [int(number) for number in said.groups()] == [made["n_runs"], made["n_factors"], made["resolution"]]

    # The shipped design is an earlier release's, and the text says how it differs from today's.
    shipped = _runs("screen_coded.csv")
    differ = {
        name for old, new in zip(shipped, made["design_coded"], strict=True) for name in old if old[name] != new[name]
    }
    named = re.search(r"Its `(\w+)` column is not the one returned today", _flat(example))
    assert differ == {named[1]}
    patterns = [
        _call("evaluate_design", {"design_matrix": runs, "metric": "moment_aberration"})["moment_aberration"]["pattern"]
        for runs in (shipped, made["design_coded"])
    ]
    assert patterns[0] == pytest.approx(patterns[1])
    assert shipped == [{key: run[key] for key in run if key != "Yield"} for run in _runs("screen_results.csv")]


def test_the_example_quotes_what_verify_design_prints(example, capsys):
    block = re.search(r"\$ python scripts/verify_design\.py examples/(\S+) (.*)\n\n([^`]*)```", example)
    code = _script("verify_design").main([str(EXAMPLES / block[1]), *block[2].split()])
    printed = capsys.readouterr().out.replace(str(EXAMPLES / block[1]), f"examples/{block[1]}")
    assert code == 0
    assert _flat(block[3]) == _flat(printed)


def test_the_example_quotes_the_effects_largest_first(example, analysis):
    block = re.search(r"Effects, largest first:\n\n```\n(.*?)```", example, flags=re.DOTALL)
    quoted = [re.fullmatch(r"(.*?) {2,}(-?[\d.]+)", line).groups() for line in block[1].splitlines()]
    ranked = sorted(analysis["effects"].items(), key=lambda item: -abs(item[1]))
    assert [term for term, _ in quoted] == [term for term, _ in ranked[: len(quoted)]]
    assert all(_agrees(number, analysis["effects"][term]) for term, number in quoted)
    rest = [abs(value) for _, value in ranked[len(quoted) :]]
    below = re.search(r"The other (\w+) are below ([\d.]+\d)", example)
    assert (below[1], len(rest)) == ("nine", 9)
    assert max(rest) < float(below[2])


def test_the_example_quotes_the_lenth_margins_and_the_effects_past_them(example, analysis):
    lenth = analysis["lenth_method"]
    found = re.search(r"PSE ([\d.]+\d), margin of error ([\d.]+\d), simultaneous margin ([\d.]+\d)\.", _flat(example))
    assert all(_agrees(number, lenth[key]) for number, key in zip(found.groups(), ("PSE", "ME", "SME"), strict=True))
    # "Temperature, Catalyst and the first of the interaction rows clear both. Nothing else clears either."
    assert "Temperature, Catalyst and the first of the interaction rows clear both thresholds" in _flat(example)
    assert {row["term"] for row in lenth["effects"] if row["active_SME"]} == {"Temperature", "Catalyst", CHAIN}
    assert {row["term"] for row in lenth["effects"] if row["active_ME"]} == {"Temperature", "Catalyst", CHAIN}
    assert "the other eleven effects fall on it" in _flat(example)
    assert sum(not row["active_ME"] for row in lenth["effects"]) == 11


def test_the_example_reads_the_alias_chain_as_one_effect(example, analysis):
    assert analysis["alias_chains"][CHAIN] == ["Temperature:Catalyst", "Time:Stir", "Pressure:Solvent"]
    shared = re.search(r"share one row, and one number: ([\d.]+\d)\.", _flat(example))
    assert _agrees(shared[1], analysis["effects"][CHAIN])


def test_folding_on_temperature_is_what_separates_the_chain(example):
    assert '`fold_on: "Temperature"`; folding every factor leaves the chain as it is' in _flat(example)
    runs = _runs("screen_coded.csv")
    chains = []
    for fold in ({"fold_on": "Temperature"}, {}):
        both = _call("augment_design", {"existing_design": runs, "augmentation_type": "foldover", **fold})
        payload = {"design_matrix": both["augmented_design"], "metric": "alias_structure", "max_alias_order": 2}
        chains.append(_call("evaluate_design", payload)["alias_structure"])
    assert not any("Temperature:Catalyst" in chain for chain in chains[0])
    assert "Temperature:Catalyst = Time:Stir + Pressure:Solvent" in chains[1]


def test_the_example_quotes_the_diagnostics(example, analysis):
    residuals, summary = analysis["residual_diagnostics"], analysis["model_summary"]
    flat = _flat(example)
    assert _agrees(re.search(r"Durbin-Watson ([\d.]+\d) ", flat)[1], residuals["durbin_watson"])
    assert _agrees(re.search(r"\(`r_squared_adj`\) of ([\d.]+\d)\.", flat)[1], summary["r_squared_adj"])
    cook = re.search(r"Cook's distance \(([\d.]+) here\)", flat)[1]
    assert all(_agrees(cook, distance) for distance in residuals["cooks_distance"])
    assert max(residuals["leverage"]) == pytest.approx(min(residuals["leverage"]))
    assert residuals["breusch_pagan"]["p_value"] is None
    assert residuals["note"]
    assert summary["df_residual"] == 1


def test_the_report_of_the_example_states_the_effects_it_found(example, analysis):
    effects = analysis["effects"]
    report = _flat(example.partition("## 10. What to report")[2].partition("## 11.")[0])
    temperature, catalyst, chain = effects["Temperature"], effects["Catalyst"], effects[CHAIN]
    claims = {
        r"increases yield by about ([\d.]+) percentage points on average": temperature,
        r"from 0\.5 to 2\.0 % adds about ([\d.]+\b)": catalyst,
        r"a clear interaction of about ([\d.]+) points": chain,
        # An interaction is half the difference between a factor's effects at the two levels of the other.
        r"raising the temperature adds about ([\d.]+) points at 2\.0 % catalyst": temperature + chain,
        r"and about ([\d.]+) at 0\.5 %": temperature - chain,
    }
    for pattern, value in claims.items():
        assert _agrees(re.search(pattern, report)[1], value), pattern


def test_no_number_with_decimals_of_the_analysis_goes_unchecked(example, analysis):
    """A decimal number added to steps 6 to 10 is one that the analysis returned, or a setting of the study."""
    steps = example.partition("## 6. Analyze")[2].partition("## 11.")[0]
    returned = [*map(abs, analysis["effects"].values())]
    returned += [analysis["lenth_method"][key] for key in ("PSE", "ME", "SME")]
    returned += [analysis["residual_diagnostics"]["durbin_watson"], analysis["model_summary"]["r_squared_adj"], 1.0]
    quoted = re.findall(r"\d+\.\d+", steps)
    settings = {"0.5", "2.0"}  # the range of Catalyst; "below 0.5" has its own check
    unknown = [number for number in quoted if number not in settings and not any(_agrees(number, v) for v in returned)]
    assert quoted
    assert unknown == []


# ---------------------------------------------------------------------------
# The lists and the rules of SKILL.md
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def skill() -> str:
    return _text("SKILL.md")


@pytest.fixture(scope="module")
def specs() -> dict[str, dict]:
    discover_tools()
    return {spec["name"]: spec for spec in get_tool_specs()}


def _enum(spec: dict, field: str) -> list[str]:
    """Return the values that the input model of a tool allows for ``field``."""
    described = spec["input_schema"]["properties"][field]
    return next(choice["enum"] for choice in [described, *described.get("anyOf", [])] if "enum" in choice)


def test_the_skill_states_the_budget_split_the_tool_returns(skill, strategy):
    said = re.search(
        r"for seven factors and (\d+) runs it gives (\d+) to screening, (\d+) to optimization "
        r"and (\d+) to confirmation",
        _flat(skill),
    )
    inputs = json.loads(_text("examples", "strategy_spec.json"))
    assert (len(inputs["factors"]), inputs["budget"]) == (7, int(said[1]))
    split = {"Screening": int(said[2]), "Optimization": int(said[3]), "Confirmation": int(said[4])}
    assert split == strategy["budget_allocation"]
    # One rule in one place: no reference states a split of its own.
    everywhere = _flat(skill + "".join(_text("references", path.name) for path in SKILL.glob("references/*.md")))
    assert not re.search(r"\b(third|quarter|half)\b[^.]{0,30}\b(budget|screening|optimization)\b", everywhere)


def test_the_skill_names_every_design_type(skill, specs):
    listed = re.search(r"Design types available: (.*?)\. Omit `design_type`", _flat(skill))
    assert sorted(re.findall(r"`(\w+)`", listed[1])) == sorted(_enum(specs["generate_design"], "design_type"))


def test_the_skill_names_every_analysis_type(skill):
    listed = re.search(r"Analysis types: (.*?)\. ", _flat(skill))
    assert sorted(re.findall(r"`(\w+)`", listed[1])) == sorted(_ANALYSIS_REGISTRY)


def test_the_skill_counts_and_names_every_plot_type(skill, specs):
    plots = _enum(specs["visualize_doe"], "plot_type")
    assert int(re.search(r"(\d+) plot types", skill)[1]) == len(plots)
    listed = re.search(r"Plot types\n-+\n(.*?)\n\n", _text("scripts", "render_plot.py"), flags=re.DOTALL)
    names = re.sub(r"^[A-Z][\w ]*:", "", listed[1], flags=re.MULTILINE)
    assert sorted(re.findall(r"\w+", names)) == sorted(plots)


def test_the_skill_names_only_tools_the_registry_has(skill, specs):
    named = re.findall(r"^\| `(\w+)` \|", skill, flags=re.MULTILINE)
    assert len(named) > 20
    assert set(named) <= set(specs)


def test_the_three_scripts_pin_one_release():
    pins = {
        name: re.search(r"process-improve(?:\[plotting\])?>=([\d.]+)", _text("scripts", name))[1]
        for name in ("doe_tool.py", "render_plot.py", "verify_design.py")
    }
    assert len(set(pins.values())) == 1, pins
    changelog = (SKILL.parents[1] / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## [{pins['doe_tool.py']}] - " in changelog


# ---------------------------------------------------------------------------
# What verify_design.py says of a design
# ---------------------------------------------------------------------------


def _verified(design: pd.DataFrame, folder: Path, capsys, *options: str) -> tuple[int, str]:
    path = folder / "design.csv"
    design.to_csv(path, index=False)
    code = _script("verify_design").main([str(path), *options])
    return code, _flat(capsys.readouterr().out)


@pytest.mark.parametrize(("word", "above"), [("AB", 3), ("ABC", 4), ("ABCD", 5)])
def test_verify_design_names_the_first_moment_above_its_bound(tmp_path, capsys, word, above):
    design = pd.DataFrame(itertools.product([-1, 1], repeat=len(word)), columns=list(word))
    design["Z"] = design.prod(axis=1)
    # By hand: the pairs of runs agree in d columns, and K_t is the mean of d^t. The bound is that mean
    # over the full factorial of the same factors, each run of it taken 1/2 times (an orthogonal array
    # of full strength), the diagonal left out.
    runs = design.to_numpy()
    full = np.array(list(itertools.product([-1, 1], repeat=len(word) + 1)))
    n, m = runs.shape
    agree = (m + runs @ runs.T) / 2
    agree_full = (m + full @ full.T) / 2
    moments = [((agree**t).sum() - n * m**t) / (n * (n - 1)) for t in range(1, m + 1)]
    bounds = [((agree_full**t).sum() / 4 - n * m**t) / (n * (n - 1)) for t in range(1, m + 1)]
    assert all(moment >= bound - 1e-9 for moment, bound in zip(moments, bounds, strict=True))
    first = next(t for t in range(1, m + 1) if moments[t - 1] > bounds[t - 1] + 1e-9)
    assert first == above
    _, printed = _verified(design, tmp_path, capsys)
    assert f"First moment above its lower bound: K_{above}" in printed


def test_verify_design_says_that_a_full_factorial_aliases_nothing(tmp_path, capsys):
    design = pd.DataFrame(itertools.product([-1, 1], repeat=3), columns=list("ABC"))
    code, printed = _verified(design, tmp_path, capsys, "--require-resolution", "5")
    assert code == 0
    assert "A full factorial: no main effect or interaction is aliased with another." in printed
    assert "First moment" not in printed


def test_verify_design_says_what_a_resolution_vi_fraction_aliases(tmp_path, capsys):
    design = pd.DataFrame(itertools.product([-1, 1], repeat=5), columns=list("ABCDE"))
    design["F"] = design.prod(axis=1)  # ABC = DEF, and AB = CDEF
    code, printed = _verified(design, tmp_path, capsys, "--require-resolution", "6")
    assert code == 0
    assert "aliased only with interactions of four or more factors" in printed


def test_verify_design_fails_a_design_below_the_resolution_asked_for(tmp_path, capsys):
    design = pd.DataFrame(itertools.product([-1, 1], repeat=2), columns=list("AB"))
    design["C"] = design["A"] * design["B"]
    code, printed = _verified(design, tmp_path, capsys, "--require-resolution", "4")
    assert code == 3
    assert "resolution 3 is below the required 4. Main effects are clear of each other but aliased" in printed


# ---------------------------------------------------------------------------
# Statements about one tool's inputs and results
# ---------------------------------------------------------------------------


def test_the_skill_says_which_analysis_takes_a_known_sigma(specs):
    said = "Leave `sigma_known` false for an analysis with the `analyze_experiment` tool, which takes no sigma"
    assert said in _flat(_text("references", "verification.md"))
    assert "sigma" not in specs["analyze_experiment"]["input_schema"]["properties"]
    assert "sigma" in inspect.signature(analyze_experiment).parameters
    for tool in ("evaluate_design", "compare_designs", "visualize_doe"):
        assert "sigma_known" in specs[tool]["input_schema"]["properties"]


def test_the_evaluate_design_call_of_the_skill_returns_every_metric_it_asks_for():
    text = _text("references", "verification.md")
    call = json.loads(re.search(r"call evaluate_design --input '(\{.*?\})'", text, re.DOTALL)[1].replace("[...]", "[]"))
    call["design_matrix"] = _runs("screen_coded.csv")
    result = _call("evaluate_design", call)
    assert [metric for metric in call["metric"] if result[metric] is None] == []
    assert "`d_efficiency` and `vif` then come back null" in _flat(text)
    del call["model"]
    assert [metric for metric in call["metric"] if _call("evaluate_design", call)[metric] is None] == [
        "d_efficiency",
        "vif",
    ]


def test_the_effect_size_of_the_power_is_half_the_change_from_low_to_high():
    assert "give half the change from the low to the high setting" in _flat(_text("references", "verification.md"))
    runs = [dict(zip("ABC", signs, strict=True)) for signs in itertools.product([-1, 1], repeat=3)] * 2
    call = {"design_matrix": runs, "metric": "power", "model": "main_effects", "effect_size": 1.0, "sigma": 1.0}
    # A change of 2 from low to high, over the standard error of a difference of two means of 8 runs.
    df, shift = 16 - 4, 2 / (2 / math.sqrt(16))
    limit = stats.t.ppf(0.975, df)
    expected = stats.nct.sf(limit, df, shift) + stats.nct.cdf(-limit, df, shift)
    assert _call("evaluate_design", call)["power"]["A"] == pytest.approx(expected, rel=1e-6)


def test_the_pareto_chart_shows_what_the_skill_says(skill, analysis):
    assert "analyzed without `lenth_method`, gets a Pareto chart of t ratios" in _flat(skill)
    without = {key: value for key, value in analysis.items() if key != "lenth_method"}
    ranked = [
        _call("visualize_doe", {"plot_type": "pareto", "analysis_results": results})["data"]["metadata"].get(
            "ranked_by"
        )
        for results in (without, analysis)
    ]
    assert ranked[0] == "t"
    assert ranked[1] != "t"
