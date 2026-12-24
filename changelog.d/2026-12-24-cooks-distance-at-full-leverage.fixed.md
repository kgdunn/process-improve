- **A run that the model fits whatever its response has no Cook's distance.** Such a run, for example each of four
  corner runs alone in a block with their interaction in the model, has a leverage of 1 and a residual of rounding
  error. `residual_diagnostics` gave `None` for its Cook's distance and studentized residuals only where the leverage
  came out as exactly 1.0. With factors in actual units it came out one rounding error below, and the quotient of the
  two rounding errors was reported: a Cook's distance of 6 to 10 on one machine and 2,194 on another, for a run with
  a residual of 1e-13. All three are now `None` for a leverage of 1 to rounding.
