# Analyzing experimental results

Read this once results are in hand. The order matters: diagnostics before
conclusions, always.

## The sequence

1. **Look at the raw data first.** Plot the response against run order. A
   trend there means something drifted during the experiment, and no amount of
   modeling fixes it silently. Check for values that are impossible rather
   than merely surprising.
2. **Fit the model.** `analyze_experiment` with `analysis_type` including
   `effects` and `anova`. Start with `model: "interactions"` for a factorial;
   only go to `quadratic` if the design supports it.
3. **Check the residuals before reading any p-value.**
   `residual_diagnostics`. See the traps below.
4. **Test for lack of fit** if the design has center points or replicates.
   Significant lack of fit means the model form is wrong, and the effect
   estimates are not to be trusted regardless of their p-values.
5. **Test for curvature** if there are center points. Significant curvature
   means a two-level design has hit its limit and the next stage needs axial
   points.
6. **Identify the real effects.** With replication, use the ANOVA F-tests.
   Without, use `lenth_method`.
7. **Report effect sizes in response units**, not just significance. "Raising
   temperature by 30 C increases yield by 14 percentage points" is useful;
   "temperature was significant at p < 0.05" is not, on its own.
8. **Plot.** Pareto or half-normal first, then main effects and interactions
   for what survived.

## Unreplicated factorials

A 2^k design run once has zero degrees of freedom for error if you fit every
interaction, so there is nothing to test against and the ANOVA is undefined.
This is the normal case for screening, not a mistake.

Use `lenth_method`. It estimates the noise from the smallest effects on the
assumption that most of them are inert, which is the same effect-sparsity
assumption that justified running a fractional design in the first place.

The half-normal plot is the visual version of the same idea: inert effects
fall on a straight line through the origin, and the ones that matter fall off
it to the right. It is often more persuasive to a user than a p-value, because
they can see the gap.

When the model's columns are not orthogonal in the design (a Plackett-Burman
design fitted with interactions, a supersaturated design, a factorial that lost
a run), the coefficients are not separate estimates. `lenth_method` then returns
orthogonal contrasts in their order of entry (`contrasts="orthogonal"`) and a
`lenth_note`. Pass the note on, and read each effect as what its term adds
beside the terms entered before it, not as the term's own effect.

Do not pool high-order interactions into an error term without saying so. It
is a defensible move when the design is resolution V or better and the
three-factor interactions are genuinely believed negligible, but it is a
judgment call and it should be stated, not slipped in.

## Effect heredity and hierarchy

Two principles that should shape which models you are willing to fit:

- **Hierarchy**: if an interaction `A:B` is in the model, keep `A` and `B` too,
  even if their individual p-values are unimpressive. Models that violate this
  are not invariant to how the factors were coded, which means the conclusions
  depend on an arbitrary choice.
- **Heredity**: an interaction between two factors that both look inert is
  much more likely to be noise than a real effect. Treat such a finding with
  suspicion, and prefer confirming it before acting on it.

`model_selection` respects these. Hand-built formulas may not, so check.

## Selecting terms: by AICc or by p-value

`model_selection` searches for the terms the data support, one term at a time.
By default it goes by AICc. With `"criterion": "p_value"` it is stepwise
regression: `direction` is `forward`, `backward` or `mixed` (the default), and
`p_enter` and `p_leave` are the significance level unless given.

A search by p-value takes the best of several tests at each step, so from pure
noise it selects a term more often than `p_enter` says. The result says how
often on these runs, as `familywise_error_rate`: on a 2^5 factorial with the 15
main effects and two-factor interactions as candidates, 0.23 at thresholds of
0.05 and 0.79 at 0.25. Report that number with the model. To hold it at the
significance level, run the search again with `p_enter` set to the result's
`p_enter_for_significance_level`.

## Residual diagnostics: the traps

Run `residual_diagnostics` every time and actually read it.

- **Funnel shape** in residuals-vs-fitted: the variance grows with the mean.
  Very common for yields, counts, times and concentrations. Fix with a
  transformation, usually log; `box_cox` will suggest the exponent. This is
  the single most common real problem in practice.
- **Curvature** in residuals-vs-fitted: the model is missing a quadratic term,
  or the response genuinely bends. Confirm against the center-point curvature
  test.
- **Trend** in residuals-vs-run-order: something drifted. Ambient conditions,
  a reagent degrading, an instrument going out of calibration. If run order
  was recorded, this is detectable; if the runs were not randomized, it is
  indistinguishable from a factor effect, which is precisely why
  randomization matters. Keep the design's `RunOrder` column in
  `design_matrix`: `residual_diagnostics` then reports the residuals' lag-1
  autocorrelation in run order under `run_order`, with a `note` when it is
  more than twice its standard error. The top-level `durbin_watson` is in the
  rows' order, which means little for results entered in standard order.
- **Outliers**: investigate before deleting. A point that is genuinely a
  transcription error can go. A point that is merely inconvenient stays. If
  one is dropped, say so in the report and show the analysis both ways.
  To find one, call `visualize_doe` with `plot_type: "residuals_vs_order"` (or
  `"residuals_vs_fitted"`) and `studentized: true`: each run's externally
  studentized residual, with two limits. `data.metadata` names the runs beyond
  each by the analysis's `run_labels` (`run_labels_beyond_individual`,
  `run_labels_beyond_simultaneous`); its `rows_beyond_*` count from 1 among the
  fitted runs only, so a run left out for a missing response shifts them. Judge a run that was suspect before the analysis by the individual
  limit, and the largest residual of the experiment by the simultaneous one.
  Do not use a fixed limit of 3: with fewer than ten residual degrees of
  freedom the internally studentized residual cannot reach it.
- **Fat tails on the normal probability plot**: usually a transformation
  problem rather than a broken model.

`plot_type: "actual_vs_predicted"` is the first look at a fit: the responses
against the fitted values, with the RMSE, R-squared and the whole-model
p-value in the title and in `data.metadata`.

A high R-squared with patterned residuals is worse than a low R-squared with
clean ones, because it is confidently wrong. Report R-squared adjusted rather
than raw R-squared, since raw R-squared rises whenever a term is added.
R-squared predicted, when available, is the honest one: a large gap between
adjusted and predicted means the model is fitting noise.

## Mixtures

Fit a blend with a Scheffe model (`model: "scheffe_quadratic"`, with
`"effects"` in `analysis_type`). The plots over a box do not apply to
proportions that sum to 1. Two plots do:

- `plot_type: "cox_trace"`: the fitted response as each component rises and
  the others make room in proportion. A steep line is a component the response
  depends on, and a curved line is one that blends non-linearly. An effect is
  the difference between a line's two ends, so a curved line can move by more
  than its effect: read the line.
- `plot_type: "ternary"`: contours of the fitted response over three
  components, with the runs. Of four components or more, name three in
  `factors_to_plot` and hold the others at proportions in `hold_values`.
  `data.metadata` gives the lowest and the highest fitted response on the
  triangle with their blends, which say where to look; `optimize_responses`
  finds the best blend.

## Transformations

If `box_cox` suggests a transformation, apply it, refit and re-check the
residuals. Then remember to state results on the original scale, because
nobody thinks in log-yield. Predictions transformed back from a log fit are
medians rather than means, which is worth a footnote when the difference
matters. When the `lambda` of `box_cox` is null, its `note` says why: the
model leaves too few residual degrees of freedom to choose a power by. Fit a
smaller model, or choose the transformation from what the response is.

## Optimization

`optimize_responses` combines several responses via desirability, letting each
one be maximized, minimized or driven to a target with its own weight. A goal
with `"shape": "smooth"` never scores 0, so use it when the limits may not all
be met and the user wants the closest compromise, with a score for it.

Three cautions worth passing to the user every time:

- The optimum is a **prediction from a model**, not an observation. Its
  uncertainty grows towards the edges of the design region, and an optimum
  sitting on a boundary usually means the true optimum is outside the region
  explored. That is a reason to run another stage, not to accept the boundary.
- **Never extrapolate** beyond the factor ranges studied. The model has no
  information there and will happily produce a confident number anyway.
- **Confirm.** Run the predicted optimum, at least in triplicate, and check it
  with `confirmation_test`. Read its `confirmed` verdict, which compares the
  mean of the runs with the prediction interval for a mean of that many runs;
  `all_within_PI` checks each run separately and fails a correct model about
  one time in seven with three runs. If `confirmed` is false, the model is
  wrong somewhere and the result should not be used until that is understood.
  If it is null, read the `note`: after a study in blocks, runs made in a new
  block can be judged only when three blocks or more say how much blocks differ.

Show the optimum, do not only report it. Pass the result of
`optimize_responses` as `analysis_results` to `visualize_doe`:

- `plot_type: "overlay"`: a contour at each response's limit, the settings
  where every limit is met shaded (the sweet spot), and the best settings
  marked. `data.metadata.sweet_spot_fraction` says how much of the plot is
  inside every limit, and `sweet_spot_empty` that no setting on it is. A
  response to maximize is bounded by its `low` alone, and one to minimize by
  its `high` alone.
- `plot_type: "desirability_contour"`: the composite desirability over the
  same two factors. Contours close together at the best settings mean that a
  small change in a setting costs much.

Both hold the factors not plotted at their best settings; `factors_to_plot`
picks the two on the axes. Best settings at the edge of the sweet spot leave
no room for the settings to drift: say so.

To show what the data support, pass `design_data` beside the fit:
`plot_type: "surface_3d"` marks the runs on its slice at their measured
response, and `plot_type: "cube_plot"` marks every run. A Box-Behnken design
has no run at a corner of the cube, so every corner value of its cube plot is
a prediction beyond the runs.

A factor of labels is held at one of its labels, and `Block` at a block, in
`hold_values`; one not named is averaged over its levels. Pass the result of
`analyze_experiment` whole: its `factor_levels` and `numeric_levels` say which
levels the contrasts are between.

Draw the plot in the user's terms:

- `factor_labels` titles each factor (`{"A": "Temperature [degC]"}`), and
  `units: "actual"` draws a contour plot's axes in the factors' own units.
- `region` (the `metadata.region` of `generate_design`) shades the settings
  that cannot be run on `contour` and `prediction_variance`, and leaves them
  out of `surface_3d`. For `ternary` it draws the triangle from the
  components' lower bounds and marks the blends that cannot be run. An
  optimum drawn over settings that cannot be run misleads.
- `extent` sets how far the axes reach, in coded units, when the default
  (every run, and at least -1 to 1) is not what the user asks about.

## Analyzing a design you did not generate

Verify it first (see `verification.md`). If it turns out to be resolution II,
stop: the aliasing means the data cannot separate the effects, and any
analysis will produce numbers that look fine and mean nothing.

If the design is resolution III or IV, pull the `alias_structure` and report
the specific ambiguities alongside the effects. "The apparent B effect is
aliased with the C:D interaction" is exactly the sort of caveat that keeps a
user from over-committing to a wrong conclusion.
