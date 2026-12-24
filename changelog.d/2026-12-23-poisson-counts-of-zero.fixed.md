- **A Poisson model of counts that are all 0 is refused with its reason.** `analyze_experiment(analysis_type="glm",
  family="poisson")` stopped with "The first guess on the deviance function returned a nan"; it now says that every
  count is 0, so there is no rate to estimate.
