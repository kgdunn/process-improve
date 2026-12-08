- **A saturated generalized linear model with a dispersion to estimate.** `analyze_experiment` with
  `analysis_type="glm"` raised `ZeroDivisionError` for a model with as many parameters as runs, such as an
  unreplicated two-level design with every effect, in the gamma, inverse Gaussian and Gaussian families,
  and in any family asked for a Pearson or deviance dispersion; `dispersion="ml"` returned a dispersion
  near zero that made every standard error meaningless. Each is now refused with a reason (remove a
  term, add runs, or fix the dispersion at a number), which the tool returns as its `error`. A fixed
  dispersion, as the binomial and Poisson families have by default, still fits the model (#1680).
