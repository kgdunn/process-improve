- **The one-standard-error band says what repeats do to it.** The docstrings of `PCA`, `PLS` and
  `MBPLS.select_n_components` and the user guide now state the formula: the standard deviation over all the folds of
  all the repeats, divided by the square root of their number. It treats the repeats as independent, so the band
  narrows as `n_repeats` grows and the `"1se"` choice moves towards the lowest error. No number changes (#1978).
