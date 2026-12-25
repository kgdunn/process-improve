- **A weighted PLS fit scores a new row with a missing cell from the rows it used.** With `sample_weight`, or in `PRM`,
  the regression that stands in for a missing cell read the residuals of every row, those of weight 0 at full size. On
  the LDPE data with five rows moved far out and given weight 0, a row with two cells missing had an SPE of 2.84, where
  the fit without those five rows gives 2.52. Both now give the same `predict`, `transform`, `diagnose` and `project`
  (#1986).
- **`PLS.prediction_interval` of a weighted fit counts the rows the fit used.** It counted every row: with 17 of the 54
  LDPE rows at weight 1 and the others at 0, its half-width for `Conv` was 0.00162 instead of 0.00196. The count is now
  the effective number of rows, `(sum w)**2 / sum(w**2)`, as in the T2 limit of the same model. An unweighted fit gives
  the same scores and intervals as before (#1986).
