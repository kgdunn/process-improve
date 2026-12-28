"""Measure, rank, and ratchet down the complexity suppressions (ENG-25, #307).

The four complexity rules (`C901`, `PLR0912`, `PLR0913`, `PLR0915`) are silenced
in-line at many sites in ``src/process_improve``. Counting the ``# noqa``
comments is the obvious way to track that, and it is the wrong way: a directive
that no longer suppresses anything still counts, and a function exempted by a
`per-file-ignores` entry does not. This module asks ruff instead, with
``--ignore-noqa``, so the number is the count of functions that genuinely breach
a threshold today.

Two uses:

* ``python tools/complexity_budget.py`` prints the current counts against
  :data:`BUDGET` and ranks the worst offenders, which answers "what do I split
  next?". Exit status is non-zero when the count has grown.
* ``tests/test_complexity_ratchet.py`` calls :func:`check` so CI enforces the
  same thing, in both directions: the count may not rise, and when it falls,
  :data:`BUDGET` has to be lowered to match. That is what keeps "each release
  lowers the count" true rather than aspirational.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

#: Rules tracked by the ratchet, in the order they are reported.
RULES = ("C901", "PLR0912", "PLR0913", "PLR0915")

#: Highest count of each rule that ``src/process_improve`` may contain.
#:
#: These are a ratchet, not a target: lower them whenever a refactor earns it,
#: never raise them. A pull request that pushes a count over its budget has made
#: the code worse in the specific way #307 is about, and CI says so.
BUDGET: dict[str, int] = {
    # 25: #1981 split `allocate_budget` in three helpers, taking it under C901 and PLR0915.
    # 26: #1986 split the highlighted rows of `score_plot` in one helper, taking it under C901.
    # 27: #1149 resolved the component count of `spe_plot` and `t2_plot` in one helper, which
    # reads OPLS's named columns by their place, taking both under C901.
    # 29: #1574 gave the perturbation plot the model evaluation the contour plots use,
    # taking `PerturbationPlot.to_spec` under C901 and PLR0912.
    # 30: #1144 read PCA.select_n_components' X through the helper PLS's reads it with,
    # and #1114 checked `n_repeats` with the shared count check: each alone took it under C901.
    # 31: #1128 moved PLS NIPALS's two "no variance left" refusals into a helper MBPLS
    # shares, taking `PLS._fit_nipals` under C901.
    # 32: #1029 fitted the in-fold center and scale of PCA's element-wise
    # cross-validation with MCUVScaler, taking `_pca_ekf_press` under C901.
    # 33: #1026 built PCA.fit's Hotelling's T² as one cumulative sum through the
    # rule diagnose and project share, taking it under C901.
    # 34: #1025 read OPLS.fit's response through one pd.DataFrame call and folded
    # its two scaler checks into one factor, taking it under C901.
    # 35: 2.0.0 removed `optimize_responses`' deprecated `desirability_weights` branch,
    # taking it under C901.
    # 36: #680 replaced the chain of variant branches in `ControlChart.calculate_limits`
    # with a dispatch to each variant's fit, and its C901 suppression went with it.
    # 37: #678 removed the unreachable `raise` after `check_valid_batch_dict` in
    # `batch_dtw` (the check raises itself and never returns False), and the
    # branches of the Plotly adapter's `_layer_to_trace` and `_add_annotation` that
    # no MarkType / AnnotationType member could reach, taking all three under C901.
    # 40: #513's alias fix moved `find_aliases` out of `lm` as a flat function over
    # centered correlations, so both lose their C901 suppressions (and `find_aliases`
    # its PLR0912, `lm` its PLR0915). 42 before that.
    # 45: #639 rewrote `_run_model_selection` as a heredity-aware stepwise search
    # split into small helpers, and its C901 suppression went with it. 46 before
    # that: #208's `to_spec` in optimization_plots.py no longer branches enough to
    # breach C901. The ratchet fails on a count *below* budget precisely so the
    # saving is banked here rather than left as headroom for the next change to
    # spend silently.
    "C901": 25,
    # 16: #1149 cut the component count of every member of the family through one shared
    # helper, `components_to_fit`, taking `PLS.fit` under PLR0912.
    # 17: #1028 merged with #981 scored every Z group of `TPLS.diagnose`, none or
    # several, in one loop, which needs no branch for a model without Z and takes
    # that function under PLR0912.
    # 18: #1029 took `_pca_ekf_press` under PLR0912 (see C901).
    # 19: #1027 built PLS.cross_validate's resamples first and fitted them in one
    # loop, taking it under PLR0912.
    # 20: #1026 built PCA.select_n_components' result once after its scheme
    # branches rather than in each, taking it under PLR0912.
    # 21: #678's Plotly change took `_add_annotation` under PLR0912. 22: #513 took
    # `find_aliases` under PLR0912 (see C901). 24 before that: #604 moved
    # `PCA.fit`'s settings resolution and tolerance checks into the shared
    # `resolve_loop_settings`, taking `fit` under PLR0912.
    # 15: #1574, with C901 above.
    "PLR0912": 15,
    # 55: #1372 adds `cost_aware_design`, the public entry point that chooses a design and its run order
    # within a budget. Its eight arguments are the factors, the costs of changes, the budget and five
    # keyword-only settings, each a separate input, as `cost_aware_run_order`'s are: the cost of a run, a
    # fixed number of runs, the model, the variance ratio and the seed. Its private helpers stay under
    # every threshold.
    # 54: #1649 gives `choice_design`, `choice_d_error` and `choice_analysis` the same two
    # settings of the model, `interactions` and `opt_out`: each changes the part-worths
    # estimated, so the design, its D-error and the fit must agree on them. Their private
    # helpers stay under every threshold.
    # 51 (from 52): #1598 hands the staged analysis's subset search its second-order test as one function,
    # in place of the error variance and its degrees of freedom, which takes it under PLR0913.
    # 51: #978 gives the standalone `ellipse_coordinates` its `judged_rows`, the rows the
    # ellipse judges, which picks the law of its T2 limit. Every function and method that
    # makes that choice takes the same keyword, so the warning of the coming default can be
    # silenced at any call; the function's other seven arguments are its public signature.
    # 52: #1374 adds `suggest_next_runs`, the public entry point that proposes the next runs
    # from a Gaussian process of every run. Its eight arguments are the study (the factors,
    # its runs and the response) and five keyword-only settings, each a separate input, as
    # `recommend_next_step`'s are: the goal, the region, how many runs, whether the runs
    # scatter (the noise term) and the seed. Its private helpers stay under every threshold.
    # 50: `max-args` is now 7 in pyproject.toml, not ruff's default of 5, so the 37
    # functions of six or seven arguments no longer breach, and their PLR0913 suppressions
    # went with them. The history below counted against the default of 5.
    # 87: #793 adds `simulate_design_performance`, the public entry point that
    # simulates studies with candidate designs. Its settings are the inputs of
    # the simulation (the designs, the hypothesized process, the goal and its
    # target, the number of studies, the significance level, the seed), and the
    # last four are the ones `recommend_next_step` takes for the same judging;
    # its private helpers stay under every threshold.
    # 86: #787 adds `recommend_next_step`, the public entry point that decides a
    # study's next round. Each of its keyword-only settings is a separate input to
    # that decision (goal and target, the confirmation runs, a given model, the
    # run budget, whether the ranges may move, the confirmation size, the
    # significance level, the seed, the actions so far, the block column), as
    # `generate_design`'s are to a design; its private helpers stay under every
    # threshold, and take the settings as one `_Choices` record.
    # 85: 2.0.0 removed the deprecated `discriminate_observational` alias of
    # `find_predictive_descriptors`, and its PLR0913 suppression went with it.
    # 83, and none of the five moves is a regression any one branch introduced.
    # #598 merged `smooth_trajectories`, whose seven arguments are the two
    # smoothers' settings side by side: naming them beats a settings dict whose
    # valid keys depend on `method`. #581 gave `ttest_independent_from_df` its
    # `equal_var` switch, the honest width for two columns, a frame and three
    # switches. #374 added `surrogate` to `PCA.parallel_analysis`, because which
    # null a permutation test draws from is a first-class option of the method.
    # #208 added `_pareto_front`, whose models, goals, naming and search region are
    # four separate inputs. #375 added `PLSDA.__init__`, which mirrors
    # `PLS.__init__` and adds `decision_rule` and `priors`, so its width is
    # inherited rather than invented. All five carry a reasoned suppression, which
    # is the discipline this ratchet exists to enforce, so the budget tracks what
    # is really there rather than pretending the count did not move. #191 makes it
    # 84 with `PRM.__init__`, which like `PLSDA.__init__` mirrors `PLS.__init__`
    # and adds its own options (the three that control the reweighting loop), so
    # its width is inherited rather than invented. #605 makes it 86 with
    # `PLS.compare_cv_criteria` and `PLS.pseudo_validation_set`, the two public
    # entry points of latent-structure validation. Each of their settings controls a
    # named criterion (two permutation counts, a significance level, an angle
    # threshold, a confidence level) or is one of the published `pcvpls` options
    # (segments, scope), the same kind of first-class option as
    # `select_n_components`' own. The width stops there: the function forms forward
    # `**kwargs`, and the implementation takes a settings dataclass, so the
    # signature is written once. 56: `choice_mixed_logit` takes the model arguments of
    # `choice_analysis` (`interactions`, `opt_out`) and its own `correlated`, so its width is
    # inherited rather than invented.
    "PLR0913": 56,
    # 24: #1981 (see C901).
    # 25: #1105 moved batch_dtw's resampling onto the common time axis into a helper
    # DTWAligner shares, taking batch_dtw under PLR0915.
    # 26: TPLS.diagnose went under PLR0915, in #1028 (scores and deflation written over
    # arrays) and in #981 (each Z group scored on its own) alike.
    # 27: #1027 scored PLS.nested_cv's outer folds through the helper
    # select_n_components uses, taking it under PLR0915.
    # 28: #513 (see C901). 29 before that.
    # 30: #541 moved the SPE validity gate and the no-change prediction out of
    # `MidCourseCorrector.correct` into `predict`, so `correct` no longer breaches
    # PLR0915; the per-batch loop of `evaluate_control_policies` went into
    # `_run_decision_points` at the same time, which kept that function under
    # PLR0912 after it gained the no-change record.
    "PLR0915": 24,
}

#: Where the ratchet is headed: half of the 2026-06 baseline of 185, by v2.0.
TARGET_TOTAL = 91
TARGET_RELEASE = "2.0"

#: Package directory the budget applies to. Tests, examples and notebooks are
#: excluded: complexity there is a different (and largely accepted) trade-off.
PACKAGE = Path(__file__).resolve().parents[1] / "src" / "process_improve"

#: ruff writes the measured value and the threshold into the message, e.g.
#: "`fit` is too complex (40 > 10)" or "Too many branches (62 > 12)".
_MEASUREMENT = re.compile(r"\((\d+) > (\d+)\)")
_DEF = re.compile(r"^\s*(?:async\s+)?def\s+(\w+)")


@dataclass(frozen=True)
class Offender:
    """One function that breaches one complexity rule."""

    code: str
    path: Path
    row: int
    function: str
    value: int
    threshold: int

    @property
    def excess(self) -> float:
        """How far past the threshold, as a multiple, so rules rank comparably."""
        return self.value / self.threshold

    def __str__(self) -> str:
        """Render the rule, the measurement and the threshold on one line."""
        return f"{self.code} {self.value:>4} > {self.threshold:<3} ({self.excess:.1f}x)"


def measure(package: Path = PACKAGE) -> list[Offender]:
    """Run ruff over `package` and return every tracked complexity breach.

    Parameters
    ----------
    package : Path
        Directory to lint. Defaults to :data:`PACKAGE`.

    Returns
    -------
    list[Offender]
        One entry per (function, rule) pair that exceeds its threshold, with
        in-line ``# noqa`` directives ignored.

    Raises
    ------
    RuntimeError
        If ruff is not installed, or fails for a reason other than reporting
        violations (exit status 1 means "found something", which is expected).
    """
    argv = [
        sys.executable,
        "-m",
        "ruff",
        "check",
        str(package),
        f"--select={','.join(RULES)}",
        "--ignore-noqa",
        "--output-format=json",
        "--no-cache",
    ]
    try:
        completed = subprocess.run(argv, capture_output=True, text=True, check=False, encoding="utf-8")  # noqa: S603 - fixed argv
    except OSError as exc:  # pragma: no cover - only when the interpreter itself is broken
        msg = f"could not run ruff: {exc}"
        raise RuntimeError(msg) from exc
    if completed.returncode not in (0, 1):
        msg = f"ruff exited {completed.returncode}: {completed.stderr.strip()}"
        raise RuntimeError(msg)

    return sorted(
        (_offender(entry) for entry in json.loads(completed.stdout)),
        key=lambda off: (-off.excess, str(off.path), off.row),
    )


def _offender(entry: dict) -> Offender:
    """Build an :class:`Offender` from one ruff JSON diagnostic."""
    match = _MEASUREMENT.search(entry["message"])
    if match is None:  # pragma: no cover - would mean ruff changed its message format
        msg = f"cannot parse a measurement out of ruff's message: {entry['message']!r}"
        raise RuntimeError(msg)
    path = Path(entry["filename"])
    row = entry["location"]["row"]
    return Offender(
        code=entry["code"],
        path=path,
        row=row,
        function=_function_name(path, row),
        value=int(match.group(1)),
        threshold=int(match.group(2)),
    )


def _function_name(path: Path, row: int) -> str:
    """Read the `def` line the diagnostic points at, for a readable report."""
    try:
        line = path.read_text(encoding="utf-8").splitlines()[row - 1]
    except (OSError, IndexError):  # pragma: no cover - the file ruff just read
        return "?"
    match = _DEF.match(line)
    return match.group(1) if match else "?"


def counts(offenders: list[Offender]) -> dict[str, int]:
    """Tally `offenders` per rule, with an explicit zero for unbreached rules."""
    tally = dict.fromkeys(RULES, 0)
    for offender in offenders:
        tally[offender.code] += 1
    return tally


def check(offenders: list[Offender] | None = None) -> list[str]:
    """Compare the measured counts against :data:`BUDGET`.

    Parameters
    ----------
    offenders : list[Offender] | None
        Result of :func:`measure`; measured afresh when omitted.

    Returns
    -------
    list[str]
        One message per rule that is off budget, empty when every rule matches
        exactly. A count above budget is a regression; a count below it means
        :data:`BUDGET` is stale and must be lowered to lock the win in.
    """
    tally = counts(measure() if offenders is None else offenders)
    problems = []
    for rule, budget in BUDGET.items():
        found = tally[rule]
        if found > budget:
            problems.append(
                f"{rule}: {found} breaches, budget is {budget}. Refactor, or justify raising the budget in #307."
            )
        elif found < budget:
            problems.append(
                f"{rule}: {found} breaches, budget is still {budget}. "
                f"Lower BUDGET['{rule}'] to {found} in tools/complexity_budget.py to keep the win."
            )
    return problems


def report(offenders: list[Offender], worst: int) -> str:
    """Render the budget table and the `worst` offenders as text."""
    tally = counts(offenders)
    total = sum(tally.values())
    lines = [f"{'rule':<9} {'found':>6} {'budget':>7}", "-" * 24]
    lines += [f"{rule:<9} {tally[rule]:>6} {BUDGET[rule]:>7}" for rule in RULES]
    lines += [
        "-" * 24,
        f"{'total':<9} {total:>6} {sum(BUDGET.values()):>7}",
        "",
        f"Target: {TARGET_TOTAL} by v{TARGET_RELEASE} ({total - TARGET_TOTAL} to go).",
        "",
        f"Worst {worst} offenders (ranked by how far past the threshold):",
    ]
    for offender in offenders[:worst]:
        where = offender.path.relative_to(PACKAGE.parents[1])
        lines.append(f"  {offender!s:<28} {offender.function}()  {where}:{offender.row}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Print the budget report; exit non-zero when a count is off budget."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worst", type=int, default=15, help="how many offenders to list (default: 15)")
    args = parser.parse_args(argv)

    offenders = measure()
    print(report(offenders, args.worst))
    problems = check(offenders)
    if problems:
        print("\n" + "\n".join(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
