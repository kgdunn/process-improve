- `PLS.fit(..., sample_weight=...)` gives a score to every row with a missing cell in X or Y. The weighted fit
  rebuilt its scores as `X @ direct_weights_`, so a row with a gap in X had NaN scores, NaN predictions and
  Hotelling's T2, and an SPE of 0 rather than its residual; the R-squared left those rows out of the residual but
  not of the total, which overstated it. Weights of 1 now give the fit without weights. PRM and PLS-DA, which fit
  through it, follow (#1149).
