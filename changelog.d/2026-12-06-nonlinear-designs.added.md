- **Optimal designs for a model that is nonlinear in its parameters.**
  `nonlinear_design(model, factors, parameter_priors, n_runs)` chooses the runs for a rate law, a
  dose-response curve or a logistic model, where the best runs depend on the parameters. The
  model is the mean of the response, as an expression such as
  `"v_max * substrate / (k_m + substrate)"` or as a function. Each parameter takes a best guess
  (the locally D-optimal design), a normal, lognormal or uniform prior, or the priors together are
  a table of parameter values; the runs maximise the expected log-determinant of the information
  matrix over the prior, the Bayesian D-criterion (Chaloner and Verdinelli, 1995).
  `response="binomial"` and `"poisson"` weight each run by the variance at its mean.
  `fixed_runs` holds the runs that are made already, so that a design is augmented after a
  fit. The result gives the runs, the distinct settings with their counts, the criterion, and a
  lower bound on the D-efficiency from the general equivalence theorem. The factors are
  continuous, without constraints between them (#1555).
