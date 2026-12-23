- **`robust_regression` and `OLS` give the same standard errors, leverage and influence in any units.** Both compared
  a number in the units of the data with a fixed 1.2e-7 (#1972):
  - `robust_regression` (and its tool) took an x in small units for one with no variation. 20 values between 1e-6 and
    1e-5 gave a right slope with NaN standard errors, t value and intervals, and a leverage of 1/N for every point.
  - The influence of every point was 0 in `robust_regression`, and Cook's distance was 0 in `OLS.influence_` and
    `multiple_linear_regression`, when the residual standard error was below 1.2e-7: 0 for a
    response of which 1e8 times the values give 0.185, the number that statsmodels gives for both.

  Whether x varies is now judged against the size of the x values, and whether a fit is exact against the size of the
  response and of the terms that add up to it. An exact fit still reports no influence, now also when its response is
  large or its columns are nearly collinear.
