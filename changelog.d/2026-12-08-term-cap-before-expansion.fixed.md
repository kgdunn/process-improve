- **The cap on a formula's terms, before the terms are listed.** `multistratum_anova` and `variance_components`
  applied no cap to their model, so 15 crossed factors (2^15 terms, a 29-character model) took a minute to
  build `multistratum_anova`'s matrix; they now apply `settings.max_formula_terms`, as `analyze_experiment` and
  `fit_linear_model` do. Those two asked the formula library to list every term before they counted, which
  took 13 seconds for 20 crossed factors. All four now bound the terms from the formula's parse tree, refuse a
  model past the cap in milliseconds, and list the terms only when the bound is near the cap. The
  `optimize_responses` tool takes at most 101 `n_pareto_points`, and refuses a Pareto front whose lattice of
  weights, one optimization each, holds more than 202 (10 responses at 101 points take 220) (#1682).
