- **`Resampler.summary()` gives the estimate and the standard error of each parameter**, by the formula of the
  resampling that was run: jackknife, bootstrap or fractional. The x-axis of `plot_results` now says which values its
  densities are of, and that the spread of leave-one-out estimates is not the standard error: for a mean of 100
  values it is a tenth of it (#1978).
