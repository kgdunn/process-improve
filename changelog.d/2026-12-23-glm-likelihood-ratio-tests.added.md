- **`analyze_experiment(analysis_type="glm")` gives `likelihood_ratio_tests` for a binomial or Poisson model.** Each
  term has the rise in the deviance when it leaves the model, with its `df` and `p_value`. The test holds where the
  Wald test does not, when a term separates the results: p = 0.00005 for a factor that decides the outcome of 12 runs.
