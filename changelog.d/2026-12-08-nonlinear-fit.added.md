- `fit_nonlinear` fits a nonlinear model to the runs that are made, by maximum likelihood for a normal,
  binomial or Poisson response, and returns the estimates, their standard errors and covariance, and 256
  parameter values spread over the estimates' approximate distribution. Pass those values to
  `nonlinear_design` as the prior, with the runs as `fixed_runs`, to add runs to a nonlinear design
  ([#1555](https://github.com/kgdunn/process-improve/issues/1555)).
