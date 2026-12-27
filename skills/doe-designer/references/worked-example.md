# Worked example: screening seven factors

A complete session, start to finish. Every number below came from actually
running these commands on the files of `examples/`; nothing is illustrative.

The situation: a chemist wants to raise the yield of a reaction. They can
think of seven things that might matter and can afford about 40 runs.

## 1. Interview

Established by asking:

- **Response**: Yield, in percent. Maximize. Measurement repeatability about
  1 percentage point.
- **Factors**: Temperature (150-180 C), Time (30-90 min), Catalyst
  (0.5-2.0 %), Pressure (1-3 bar), Stir (200-600 rpm), pH (5-8),
  Solvent (10-30 %).
- **Budget**: 40 runs, about six weeks.
- **Constraints**: none prohibitive.
- **Prior knowledge**: none firm. Temperature is suspected to matter.

Seven factors and no firm prior knowledge means this is a screening problem,
not an optimization problem. Do not reach for a response surface here.

## 2. Strategy

```bash
python scripts/doe_tool.py call recommend_strategy --input examples/strategy_spec.json
```

Returned a three-stage plan:

| Stage | Design | Runs | Purpose |
|---|---|---|---|
| 1. Screening | Definitive screening design, 4 center points | 20 | Find the vital few among 7 factors, and test for curvature |
| 2. Optimization (conditional) | CCD, 3 center points, face-centered | 17 | Quadratic surface on the survivors, only if screening calls for it |
| 3. Confirmation | 3 replicates at the optimum | 3 | Check the prediction holds |

Stage 2 comes back with `conditional: true` and a `run_if` saying when it is
needed: a DSD already fits the full quadratic in any three factors, so with
three or fewer active factors the study goes straight to confirmation. The
plan therefore needs 23 runs (`minimum_total_runs`) or 40 (`total_estimated_runs`).
It also returned transition rules worth quoting to the user, because they say
in advance what to do with each outcome: 0-1 significant factors means the
ranges were too narrow (or the measurement system is the problem); 2-5 means
proceed to optimization; 6+ means split the factors into subgroups; curvature
detected at the center points means proceed to optimization as well.

We chose a 16-run resolution IV fractional factorial for stage 1 instead of
the plan's 20-run DSD. Both keep every main effect clear of the two-factor
interactions. The fraction also estimates the two-factor interactions, in
alias chains, and this process is one where a temperature-by-catalyst
interaction is chemically plausible; the DSD's extra strength, a curvature
test factor by factor, matters less at this stage. Either choice is well
inside budget.

## 3. Generate

```bash
python scripts/doe_tool.py call generate_design --input examples/design_spec.json --output design.json
```

with `design_type: "fractional_factorial"`, `resolution: 4`,
`n_center_points: 0`. Returned 16 runs, 7 factors, declared resolution 4, with
both `design_coded` and `design_actual` (real units), their rows already in the
randomized order to run them. `run_order` gives each row's place in the standard
order, for reference.

The steps below use `examples/screen_coded.csv`, which an earlier release made
from the same input. Its `pH` column is not the one returned today; the two
designs have the same resolution and the same moment aberration pattern.

## 4. Verify

Never skip this.

```bash
$ python scripts/verify_design.py examples/screen_coded.csv --require-resolution 4 --expect-runs 16 --expect-factors 7

examples/screen_coded.csv
  16 runs x 7 factors
  Resolution IV (strength 3)
  Main effects are clear of each other and of two-factor interactions, but some
  pairs of two-factor interactions are aliased with each other. The standard
  screening choice.
  Moment aberration pattern: 3.267, 11.67, 42.47, 157.3, 591.3, 2252, 8666
  First moment short of its lower bound: K_4

PASSED: every requested check is satisfied.
```

The matrix really is resolution IV, and the pattern matches the published
minimum aberration 2^(7-3) design, so this is not merely resolution IV but the
best 16-run 7-factor design there is.

What to tell the user: *you will learn which of the seven factors matter, and
you will not confuse a main effect with an interaction. You will not be able
to tell certain pairs of interactions apart from each other. If an interaction
turns out to matter, a follow-up will be needed to say which one it is.*

## 5. Run sheet

Hand over `design_actual` in real units, in the order its rows are listed, with
an empty Yield column: the rows are already in the randomized run order, so do
not sort them by `run_order`. Stress that the order is deliberate and should not be
rearranged for convenience: it is what protects the results against drift.

## 6. Analyze

```bash
python scripts/doe_tool.py call analyze_experiment --input analysis_spec.json --output analysis.json
```

with the runs of `examples/screen_results.csv` as `design_matrix`,
`response_column: "Yield"`, `model: "interactions"` and
`analysis_type: ["effects", "lenth_method", "residual_diagnostics"]`.

Lenth's method rather than an F-test, because 16 runs fitting main effects
plus interactions leaves no clean degrees of freedom for error.

Effects, largest first:

```
Temperature                                          13.14
Catalyst                                              8.78
Temperature:Catalyst + Time:Stir + Pressure:Solvent   5.32
pH                                                    0.76
Temperature:Pressure + Time:pH + Catalyst:Solvent     0.53
```

The other nine are below 0.5.

Lenth's method: PSE 0.540, margin of error 1.418, simultaneous margin 2.910.
Temperature, Catalyst and the first of the interaction rows clear both
thresholds comfortably. Nothing else clears either.

## 7. The teaching moment

Look at the name of the third effect. `Temperature:Catalyst`, `Time:Stir` and
`Pressure:Solvent` share one row, and one number: 5.32.

That is not a formatting choice and it is not a bug. It is the resolution IV
aliasing showing up in the data: those three interactions sit in the same
alias chain, so the design cannot distinguish them. The experiment measured
their *sum*, and the analysis reports that sum once, under all three names.
`alias_chains` in the result lists the interactions behind each such name.
Never divide the number among the three, and never report it as the effect of
one of them without saying that it is a choice.

This is exactly what the verification step warned about, made concrete. Say
so to the user in those terms, because it is the difference between a report
they can act on and one that quietly misleads them.

Which of the three is real? Effect heredity says the interaction between two
factors that both have large main effects is far more likely than one between
four inert factors, so `Temperature:Catalyst` is the sensible bet. But it is a
bet. Confirming it needs more runs: a fold-over on Temperature via
`augment_design` (`fold_on: "Temperature"`; folding every factor leaves the chain
as it is), or simply carrying all three candidates into a stage 2 design that
separates them.

## 8. Diagnostics

`residual_diagnostics` returned Durbin-Watson 2.50 (no autocorrelation
concern), no Breusch-Pagan test (its `note` says why: with one residual degree
of freedom every residual has the same size). `model_summary` gives an adjusted
R-squared (`r_squared_adj`) of 0.9996.

One caution: with one residual degree of freedom, every point has identical
Cook's distance (1.0 here) and leverage. That is a property of the design, not a
signal about the data, and the Shapiro-Wilk test on residuals from such a fit is
not meaningful either. Do not over-read diagnostics when there are barely any
residual degrees of freedom; the half-normal plot is more informative.

## 9. Plot

```bash
python scripts/render_plot.py --analysis analysis.json --type pareto --output pareto.png
python scripts/render_plot.py --analysis analysis.json --type half_normal --output half_normal.png
```

The half-normal plot is the one to show. Temperature, Catalyst and the alias
chain sit far off the line; the other eleven effects fall on it. The chain is a
single point labeled with its three interactions, which makes the aliasing
self-evident.

## 10. What to report

> Two of the seven factors drive yield. Raising temperature from 150 to 180 C
> increases yield by about 13 percentage points on average; raising catalyst
> from 0.5 to 2.0 % adds about 9. The other five (time, pressure, stirring, pH,
> solvent) had no detectable effect of their own over the ranges tested.
>
> There is also a clear interaction of about 5.3 points, most plausibly
> between temperature and catalyst, but this design cannot separate it from
> two others: time with stirring, and pressure with solvent. If it is
> temperature with catalyst, raising the temperature adds about 18 points at
> 2.0 % catalyst and about 8 at 0.5 %, so the size of the gain depends on the
> catalyst, but not its direction. Until that is confirmed, hold the other
> five factors fixed; after it, they can be set for convenience or cost.
>
> Sixteen of the forty-run budget are spent. Recommended next step: a central
> composite design on temperature and catalyst alone, which will find the
> optimum settings, resolve the interaction, and detect any curvature. Note
> that both effects point upward at the edge of the range tested, so the
> optimum may lie outside it: consider widening the ranges in stage 2 if that
> is chemically safe.

That last sentence is the sort of thing that comes from reading the numbers
rather than reciting them, and it is usually the most useful line in the
report.

## 11. Stage 2

```bash
python scripts/doe_tool.py call generate_design --input '{
  "factors": [{"name": "Temperature", "low": 165, "high": 200, "units": "C"},
              {"name": "Catalyst", "low": 1.0, "high": 3.0, "units": "pct"}],
  "design_type": "ccd", "n_center_points": 3, "alpha": "rotatable"}'
```

Then analyze with `model: "quadratic"`, add `lack_of_fit` and
`curvature_test`, optimize with `optimize_responses`, and confirm the
predicted optimum with three replicates checked by `confirmation_test`.
