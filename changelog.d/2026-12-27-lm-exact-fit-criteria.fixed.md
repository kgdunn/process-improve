- **The summary of `lm`, and of the `fit_linear_model` tool, prints no log-likelihood, AIC or BIC for a model that fits
  every run exactly.** Its likelihood has no bound. An unreplicated 2² with its interaction printed a log-likelihood of
  `inf` and an AIC of `-inf`, or large numbers made of rounding; the summary now shows `---`, where
  `analyze_experiment` gives `None`.
