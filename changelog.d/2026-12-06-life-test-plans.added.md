- **Accelerated life test plans.** `accelerated_life_test_plan(stresses, planning_values, n_units,
  censoring_time)` chooses the stress levels of a life test and the number of units at each, for
  a Weibull or a lognormal life and for one to four stresses with an Arrhenius, an inverse-power
  or a linear relationship. `criterion="quantile_variance"` gives the smallest large-sample
  variance of a quantile of life at the use conditions, and `"d_optimal"` the best joint estimate
  of the coefficients. A planning value is a number or a prior, and the plan is then the best on
  average over the prior. The result gives the expected failures at each level, the standard
  error of the log-quantile, the precision factor of its 95% confidence interval, and a lower
  bound on the plan's efficiency. `evaluate_life_test_plan(plan, ...)` gives the same figures for
  a plan of your own. Both use the Fisher information of a location-scale regression with units
  that are censored at one time (#1554).
