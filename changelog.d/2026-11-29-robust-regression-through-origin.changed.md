- **`robust_regression(fit_intercept=False)` fits its line through the origin (#1513).** It returned the
  repeated-median slope of the line with an intercept and set the intercept to zero, so the line did not fit data
  whose intercept is not zero: for `y = 0.2 x - 0.5` over x from 10 to 20 the slope was 0.2, with every residual -0.5.
  The slope is now the weighted median of `y / x` with weights `|x|`, which is the least-absolute-deviations line
  through the origin (0.169 for those data), and each bootstrap resample is refitted the same way. The slope's
  standard error, its t value and its least-squares interval rest on the sum of squares of x, as the leverage did, so
  x values that are all equal give a slope and its interval. **This changes the numbers** of every call with
  `fit_intercept=False` whose data have an intercept other than zero; a call with an intercept returns what it did.
  The `robust_regression` tool changes with it.
