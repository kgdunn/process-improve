- **One R-squared for a model without an intercept.** `multiple_linear_regression(..., fit_intercept=False)` gave three:
  for a line forced through the origin on data far above it, `R2` was 0.81, `R2_regression_based` 30.4 and
  `R2_residual_based` -20.6. All three are now the uncentered R-squared that `R2` was, 0.81, and the docstrings say so.
  `OLS` follows (#1972).
