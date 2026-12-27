- **The `fit_pls` tool says that `rmse` and `coefficients` are of the scaled data, and gives both in the units of the
  data too.** They are in standard deviations, beside predictions in the units of Y, and nothing said so: in one example
  the RMSE read 0.10 for predictions near 50, where it is 2.06 in the units of Y. `rmse_original_units`,
  `coefficients_original_units` and `intercept_original_units` are new; the other fields are as before.
