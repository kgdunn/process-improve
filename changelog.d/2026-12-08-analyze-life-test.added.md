- **Fit an accelerated life test.** `analyze_life_test(data, stresses)` fits the model that
  `accelerated_life_test_plan` plans for, by maximum likelihood, to units that failed and units still
  running, each stopped at its own time: a Weibull or lognormal life whose logarithm falls in a straight
  line with the Arrhenius, inverse power or linear function of each stress. It gives the life at use,
  each stress's coefficient and `sigma` with standard errors from the observed information and
  confidence intervals, the chosen quantile of life at the use conditions with its precision factor, and
  the estimates as `planning_values` for the next plan
  ([#1554](https://github.com/kgdunn/process-improve/issues/1554)).
