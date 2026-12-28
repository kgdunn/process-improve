- **`Resampler` leaves out the fraction of rows it is asked for.** With `fraction_excluded=0.4` it left out half of
  the rows, with 0.3 of 100 rows 34, and above 0.5 every row, so the fit failed on an empty table. It now leaves out
  `round(fraction_excluded * N)` rows, at least one and at most all but one. Where that number is the one of before,
  as for 0.1, 0.2 and 0.5 of 100 rows, the same `random_state` draws the same rows (#1978).
