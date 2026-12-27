- **A generalized linear model whose dispersion is estimated from the runs is tested on the t distribution.**
  `analyze_experiment(analysis_type="glm")` read every p-value and interval from the normal distribution. For a gamma,
  gaussian or inverse gaussian response, or a count with `dispersion="pearson"` or `"deviance"`, a factor with no effect
  had p < 0.05 in 12% of eight-run designs with four residual degrees of freedom; it now has in 5%, and in 6% to 8%
  where the response is strongly skewed (a standard deviation of half the mean or more). The p-values of such a model
  rise and its intervals widen, by a factor of 1.42 with four degrees of freedom. The new key `reference_distribution`
  says what was read. Nothing changes for a binomial or Poisson response with its dispersion fixed. With
  `dispersion="ml"` the normal distribution stays, to reproduce the software that prints it, and `dispersion_note` now
  says how far its tests are from their level.
