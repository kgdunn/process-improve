- **The `p-value` in the details of `detect_outliers_esd` is that of the two-sided test it runs.** The statistic and
  its critical value look on both sides of the mean, and the p-value was the one-sided one, half of what it should
  be: it was at or below 0.05 in 10% of clean normal samples of 15 values. It is now twice as large (at most 1), and is
  at or below `alpha` exactly when the statistic reaches its critical value. The outliers returned are the same. The
  docstring now says what each entry of the details is, and that the p-value has no meaning with
  `robust_variant=True` (#1972).
