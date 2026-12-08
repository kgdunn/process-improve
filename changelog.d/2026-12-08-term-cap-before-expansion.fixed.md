- **The cap on a formula's terms, before the terms are listed.** `multistratum_anova` applied no cap to its
  `model`, so 15 crossed factors (2^15 terms, a 29-character model) took a minute to build its matrix,
  and the cap of `settings.max_formula_terms` that `analyze_experiment`, `fit_linear_model` and
  `variance_components` applied asked the formula library to list every term first, which took 13 seconds
  for 20 crossed factors. The four now bound the terms from the formula's parse tree, refuse a model
  past the cap in milliseconds, and list the terms only when the bound is near the cap. The
  `optimize_responses` tool takes at most 101 `n_pareto_points`, each of them an optimization (#1682).
