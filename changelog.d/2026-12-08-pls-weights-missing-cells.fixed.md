- `PLS.fit(..., sample_weight=...)` gives a score to every row with a missing cell in X or Y. The weighted fit
  rebuilt its scores as `X @ direct_weights_`, so such a row had NaN scores and the R-squared was taken over the
  complete rows only; weights of 1 now give the fit without weights. PRM and PLS-DA, which fit through it,
  follow (#1149).
