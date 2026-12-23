- **The `log_likelihood` and `aic` of a binomial model with `trials` count each run's trials once.**
  `analyze_experiment(analysis_type="glm", family="binomial", trials=...)` multiplied each run's log probability by
  its number of trials a second time. With 20 trials in each of 8 runs, a log-likelihood of -13.51 came out as
  -270.18 and an AIC of 35.02 as 548.37, and the difference between two models' AICs was wrong too, so a comparison
  could pick the wrong model. The coefficients, `log_likelihood_trials` and a model of 0 and 1 rows were right.
