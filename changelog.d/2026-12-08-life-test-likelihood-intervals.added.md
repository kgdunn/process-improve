- `analyze_life_test` adds likelihood-ratio confidence intervals: columns `likelihood_ci_low` and
  `likelihood_ci_high` in `coefficients`, and the same keys in `quantile_at_use`. With few failures
  they are more accurate than the large-sample (Wald) intervals beside them
  ([#1554](https://github.com/kgdunn/process-improve/issues/1554)).
