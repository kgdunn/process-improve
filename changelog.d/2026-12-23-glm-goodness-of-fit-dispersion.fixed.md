- **A gamma, gaussian or inverse-gaussian model is no longer given a p-value for its fit that depends on the
  units.** `analyze_experiment(analysis_type="glm")` compared the Pearson and deviance statistics with a
  chi-squared distribution without dividing by the dispersion. The same gaussian data, with the true model, gave
  p = 1.0 with the response in one unit and 0.0 in another 10,000 times smaller. These families estimate the
  dispersion from the same statistic, so nothing is left to test: `goodness_of_fit` now has `p_value` None for the
  two, and `goodness_of_fit_note` says why. With a known `dispersion=<value>` the statistic is divided by it and
  the test is given. The tests of a count or of successes out of trials, at a dispersion of 1, do not change.
