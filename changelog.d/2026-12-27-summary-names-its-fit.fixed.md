- **Beside a `glm` or `split_plot` analysis, the `analyze_experiment` tool says that `model_summary` is the least-squares
  fit.** Its R², F test and AIC are those of ordinary least squares with every run independent, whatever analysis was
  asked for, and nothing said so: ten units a run, six runs, a binomial model with an AIC of 21.8 stood beside an
  unlabelled 14.3. The block now has a `fit` entry that names the fit it describes; its other entries are as before.
