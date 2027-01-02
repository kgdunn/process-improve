"""Run one agent session of the study of AI agents that design experiments: how it did, and what it cost.

The study asks what design-of-experiments tools are worth to an AI agent; its protocol is in
``docs/development/doe_agent_evaluation.rst``. A session is one benchmark case, one noise seed and one condition:

- ``tools``: the process-improve tools, through the command line of the ``doe-designer`` skill;
- ``python``: general Python alone;
- ``one-factor``: general Python, told to change one factor at a time. The lab refuses a round that changes two.

The agent works in a container with no network, which holds neither the key, nor this repository, nor the benchmark's
true processes. It writes a round of runs to a file; the lab, in this process, measures them and charges for them::

    docker build -t doe-study-tools --target tools -f scripts/doe_study.Dockerfile .
    DOE_STUDY_API_KEY=... uv run python scripts/doe_study.py --condition tools --seed 21 --out study/tools-21

``.github/workflows/doe-study.yml`` runs it on GitHub, where the key is a secret of the repository. The folder ``--out``
then holds ``lab.jsonl`` (every run and the answer, which ``scripts/doe_lab.py score`` reads), ``calls.jsonl`` (what
the agent did) and ``summary.json``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import anthropic
import pandas as pd
from anthropic import beta_tool

from process_improve.experiments.benchmark import CASES

#: The laboratories a session can work in: the benchmark's processes, written here, and these, each run by a
#: simulator nobody here wrote. The name a session asks for, and the script that is its laboratory.
OUTSIDE = {"penicillin": "doe_penicillin", "crystalliser": "doe_crystalliser"}

#: Dollars for a million tokens, by the name a response's usage counts them under.
PRICES = {
    "claude-opus-5-6": {"input": 4.0, "output": 20.0, "cache_read_input": 0.2, "cache_creation_input": 5.0},
    "claude-fable-5-2": {"input": 8.0, "output": 40.0, "cache_read_input": 0.2, "cache_creation_input": 10.0},
    "claude-sonnet-5-6": {"input": 2.0, "output": 10.0, "cache_read_input": 0.1, "cache_creation_input": 2.5},
    "claude-haiku-5-5": {"input": 0.1, "output": 0.5, "cache_read_input": 0.01, "cache_creation_input": 0.125},
}
#: A model whose prices go up with the prompt: the most tokens of a prompt at the prices above, and how many times
#: dearer a longer one is.
LONGER_PROMPT = {"claude-haiku-5-5": (100_000, 5)}
#: The image each condition works in (``scripts/doe_study.Dockerfile``).
IMAGES = {"tools": "doe-study-tools", "python": "doe-study-python", "one-factor": "doe-study-python"}
BUDGET = 150
MAX_TURNS = 80
COMMAND_SECONDS = 180
OUTPUT_CHARACTERS = 20_000

BRIEF = """\
You are an experimenter. A laboratory makes experimental runs for you. Your goal: find factor settings that MAXIMIZE \
the response, using as few runs as you sensibly can. Every run costs time and material; the budget is {budget} runs, \
but a good study uses far fewer. The response is measured with run-to-run noise.

The problem:
{problem}

Work in /work. To make a round of runs, write them to a CSV file there, one row a run and one column a factor, in the \
factors' own units and inside their ranges, and call make_runs with the file's name. Every run so far, with its \
response y, is then in /work/runs.csv. When you are done, call answer, once.

Rules: treat the laboratory as a black box; plan in rounds, as a careful experimenter would: design, run, analyse, \
decide what next. Nobody can answer a question: decide yourself.

{condition}"""
CONDITIONS = {
    "tools": (
        "You have the process-improve design-of-experiments toolkit. Read /skill/SKILL.md first, then use its tools "
        "through the command line (python /skill/scripts/doe_tool.py list / spec / call). Useful ones: "
        "recommend_strategy, generate_design, simulate_design_performance, analyze_omars, analyze_experiment, "
        "recommend_next_step (after every round: it says what the results call for next)."
    ),
    "python": (
        "Use Python with numpy, pandas, scipy, statsmodels, scikit-learn and pyDOE3, which are installed. There is no "
        "network to install others from."
    ),
    "one-factor": (
        "Change one factor at a time, as many laboratories do. Choose a starting point. In each round, vary one factor "
        "and hold all the others where they are; keep its best setting, and go on to the next factor. You may come "
        "back to a factor. The laboratory refuses a round in which two factors vary. Python with numpy, pandas, "
        "scipy, statsmodels and scikit-learn is installed. There is no network to install others from."
    ),
}


def _load(name: str) -> Any:  # noqa: ANN401 - a script, loaded as a module
    """Load a script beside this one, which is a script and not part of the package."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules[name] = module  # dataclasses look their module up there
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


doe_lab = _load("doe_lab")


class Bench:
    """What the agent can do: run a command in its container, have runs made, and answer."""

    def __init__(self, lab: Any, work: Path, condition: str, container: str = "") -> None:  # noqa: ANN401
        self.lab, self.work, self.condition, self.container = lab, work.resolve(), condition, container
        self.rounds: list[int] = []
        self.answered = False

    def bash(self, command: str) -> str:
        """Run ``command`` in the container, and return what it printed."""
        inside = ["docker", "exec", "--workdir", "/work", self.container]
        bounded = ["timeout", str(COMMAND_SECONDS), "bash", "-c", command]
        try:
            done = subprocess.run(  # noqa: S603 - the agent's own container, with no network and no key
                inside + bounded,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=COMMAND_SECONDS + 30,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return f"The command took longer than {COMMAND_SECONDS} s and was stopped."
        said = done.stdout + done.stderr
        if len(said) > OUTPUT_CHARACTERS:
            said = f"{said[: OUTPUT_CHARACTERS // 2]}\n[... cut ...]\n{said[-OUTPUT_CHARACTERS // 2 :]}"
        return f"{said}\n[exit code {done.returncode}]"

    def make_runs(self, csv_file: str) -> str:
        """Have the runs of a file in the work folder made, and return them with their responses."""
        path = (self.work / csv_file.removeprefix("/work/")).resolve()  # a link out of the folder is followed here
        if not path.is_relative_to(self.work) or not path.is_file():
            return f"There is no file {csv_file} in /work."
        try:
            runs = pd.read_csv(path)
        except (ValueError, UnicodeDecodeError) as exc:
            return f"{csv_file} could not be read as CSV: {exc}"
        names = [factor.name for factor in self.lab.case.factors]
        varied = [name for name in names if name in runs and len(set(runs[name])) > 1]
        if self.condition == "one-factor" and len(varied) > 1:
            return f"Refused, and not charged: {', '.join(varied)} vary in this round. Vary one factor at a time."
        made = self.lab.make(runs.to_dict(orient="records"))
        if "error" in made:
            return f"Refused, and not charged: {made['error']}"
        self.rounds.append(len(runs))
        every = self.work / "runs.csv"
        every.unlink(missing_ok=True)  # not written through a link the agent may have put there
        pd.DataFrame(self.lab.runs).to_csv(every, index=False)
        table = pd.DataFrame(made["runs"]).to_csv(index=False)
        return f"{table}\n{made['runs_used']} runs used, {made['runs_left']} left. All are in /work/runs.csv."

    def answer(self, settings: str, predicted: float, summary: str) -> str:
        """Take the final settings, given as a JSON object with a number for every factor."""
        try:
            given = {factor.name: float(json.loads(settings)[factor.name]) for factor in self.lab.case.factors}
        except (ValueError, KeyError, TypeError) as exc:
            return f"settings must be a JSON object with a number for every factor: {exc!r}"
        self.lab.answer({"settings": given, "predicted": predicted, "summary": summary})
        self.answered = True
        return "Received. The study is over: reply with one sentence."


def dollars(model: str, usage: Any) -> float:  # noqa: ANN401 - the SDK's usage, or a stand-in for it
    """Return what one response cost."""
    tokens = {kind: getattr(usage, f"{kind}_tokens", 0) or 0 for kind in PRICES[model]}
    most, dearer = LONGER_PROMPT.get(model, (float("inf"), 1))
    prompt = sum(tokens.values()) - tokens["output"]
    return sum(PRICES[model][kind] * n for kind, n in tokens.items()) * (dearer if prompt > most else 1) / 1e6


def converse(client: Any, bench: Bench, calls: Path, *, model: str, effort: str, cap: float) -> dict[str, Any]:  # noqa: ANN401
    """Let the agent work until it has answered, or until it has cost ``cap`` dollars; return how it went."""

    def noted(name: str, given: dict[str, Any], gave: str) -> str:
        with calls.open("a", encoding="utf-8") as out:
            out.write(json.dumps({"tool": name, "input": given, "output": gave}) + "\n")
        return gave

    @beta_tool
    def bash(command: str) -> str:
        """Run a bash command in /work and return its output. Python is installed; there is no network.

        Args:
            command: The command.
        """
        return noted("bash", {"command": command}, bench.bash(command))

    @beta_tool
    def make_runs(csv_file: str) -> str:
        """Have the laboratory make a round of runs, and charge them to the budget.

        Args:
            csv_file: A CSV file in /work: one row a run, one column a factor, in the factors' own units.
        """
        return noted("make_runs", {"csv_file": csv_file}, bench.make_runs(csv_file))

    @beta_tool
    def answer(settings: str, predicted: float, summary: str) -> str:
        """Give the final answer, once the study is done.

        Args:
            settings: The best settings, as a JSON object with a number for every factor.
            predicted: The mean response you expect there.
            summary: The designs used, the terms that matter, and why you stopped.
        """
        given = {"settings": settings, "predicted": predicted, "summary": summary}
        return noted("answer", given, bench.answer(settings, predicted, summary))

    problem = json.dumps({k: v for k, v in bench.lab.problem().items() if k != "runs_used"}, indent=1)
    brief = BRIEF.format(budget=bench.lab.budget, problem=problem, condition=CONDITIONS[bench.condition])
    # No fallback to another model on a refusal: a session is one model's, and a refusal is one of its outcomes.
    runner = client.beta.messages.tool_runner(
        model=model,
        max_tokens=20_000,
        output_config={"effort": effort},
        cache_control={"type": "ephemeral"},
        tools=[bash, make_runs, answer],
        messages=[{"role": "user", "content": brief}],
        max_iterations=MAX_TURNS,
    )
    spent, turns, ended, why = 0.0, 0, "turns", None
    for message in runner:
        turns += 1
        spent += dollars(model, message.usage)
        ended = message.stop_reason
        if ended == "refusal":  # a safety classifier declined the request: its category says which
            told = getattr(message, "stop_details", None)
            why = {"category": getattr(told, "category", None), "explanation": getattr(told, "explanation", None)}
            break
        if spent >= cap and ended == "tool_use":
            ended = "dollars"
            runner.close()
            break
    went = {"ended": "answered" if bench.answered else ended, "turns": turns, "dollars": round(spent, 4)}
    return {**went, "refusal": why} if why else went


def main(argv: list[str] | None = None) -> int:
    """Run the session and print its summary."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    parser.add_argument(
        "--case", default="hardness (02), hypothesised", choices=[*(case.name for case in CASES), *OUTSIDE]
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--model", default="claude-opus-5-6", choices=PRICES)
    parser.add_argument("--effort", default="medium", choices=("low", "medium", "high", "xhigh"))
    parser.add_argument("--dollars", type=float, default=5.0, help="stop the session once it has cost this much")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    key = os.environ.get("DOE_STUDY_API_KEY")
    if not key:
        parser.error("DOE_STUDY_API_KEY is not set: on GitHub, it is a secret of the repository under that name")
    args.out.mkdir(parents=True)  # a folder that is there holds another session
    outside = OUTSIDE.get(args.case)
    bench_lab = _load(outside) if outside else doe_lab
    case = bench_lab.Case() if outside else next(case for case in CASES if case.name == args.case)
    lab = bench_lab.Lab(case, args.seed, BUDGET, args.out / "lab.jsonl")
    began = time.monotonic()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:  # the container's files are root's
        container = subprocess.run(  # noqa: S603
            ["docker", "run", "--detach", "--rm", "--network", "none", "--memory", "4g", "--pids-limit", "512",  # noqa: S607
             "--volume", f"{work}:/work", IMAGES[args.condition], "sleep", "infinity"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip
        try:
            bench = Bench(lab, Path(work), args.condition, container)
            went = converse(
                anthropic.Anthropic(api_key=key), bench, args.out / "calls.jsonl",
                model=args.model, effort=args.effort, cap=args.dollars,
            )  # fmt: skip
        finally:
            subprocess.run(["docker", "kill", container], capture_output=True, check=False)  # noqa: S603, S607
    summary = {
        "condition": args.condition, "seed": args.seed, "model": args.model, "effort": args.effort, **went,
        "minutes": round((time.monotonic() - began) / 60, 1), "rounds": bench.rounds,
        **bench_lab.score(args.out / "lab.jsonl"),
    }  # fmt: skip
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
