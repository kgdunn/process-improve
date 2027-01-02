"""Read the study's sessions and say what they found: each box, and each pair of conditions compared.

Every session of ``scripts/doe_study.py`` writes a ``summary.json``. Point this at the folders they are in
(the artifacts of the "DOE agent study" workflow, unpacked) and it prints what
``docs/development/doe_agent_evaluation.rst`` reports::

    uv run python scripts/doe_study_analysis.py study/*/

Conditions met the same process seed by seed, so a difference between two of them is paired over the seeds
both ran: the mean difference, a 95% confidence interval and a paired t-test.
"""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from scipy import stats

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("folders", type=Path, nargs="+", help="folders holding the sessions' summary.json files")
args = parser.parse_args()
R = [json.loads(f.read_text(encoding="utf-8")) for d in args.folders for f in sorted(d.rglob("summary.json"))]
ok = [r for r in R if r["ended"] == "answered"]
print(f"{len(R)} sessions, ${sum(r['dollars'] for r in R):.2f}\nsessions that did not answer:")
for r in R:
    if r["ended"] != "answered":
        why = (r.get("refusal") or {}).get("category") or ""
        print(f"   {r['model']:18}{r.get('case', '')[:11]:12}{r['condition']:11}{r['seed']:3} {r['ended']} {why}")


def paired(rs, a, b, key):
    """Return the paired difference a - b over the seeds both conditions ran."""
    A = {r["seed"]: r[key] for r in rs if r["condition"] == a}
    B = {r["seed"]: r[key] for r in rs if r["condition"] == b}
    seeds = sorted(set(A) & set(B))
    d = [A[s] - B[s] for s in seeds]
    if len(d) < 3:
        return None
    t = stats.ttest_rel([A[s] for s in seeds], [B[s] for s in seeds])
    lo, hi = stats.t.interval(0.95, len(d) - 1, mean(d), stdev(d) / len(d) ** 0.5)
    return len(d), mean(d), (lo, hi), t.pvalue, mean(B[s] for s in seeds)


for case, label in (("hardness", "COATING"), ("penicillin", "PENICILLIN")):
    for m in ("claude-opus-5-6", "claude-haiku-5-5"):
        rs = [r for r in ok if r.get("case", "").startswith(case) and r["model"] == m]
        if not rs:
            continue
        print(f"\n{label}, {m}")
        for a, b in (("tools", "python"), ("tools", "one-factor"), ("python", "one-factor")):
            for key, unit in (("runs_used", "runs"), ("shortfall_in_sigma", "sd")):
                got = paired(rs, a, b, key)
                if got:
                    n, d, (lo, hi), p, base = got
                    part = f" ({d / base:+.0%})" if key == "runs_used" else ""
                    print(
                        f"   {a:6} - {b:10} {key:18} n={n:2}  {d:+7.2f} {unit}{part}"
                        f"  95% CI {lo:+6.2f} to {hi:+6.2f}  p={p:.3f}"
                    )
