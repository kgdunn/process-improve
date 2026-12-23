- **`detect_outliers_esd` and `summary_stats` give the same result in any units.** Both compared a number in the units
  of the data with a fixed 1.2e-7. In small units (a length in metres at the nanometre scale) `detect_outliers_esd`
  returned the first outlier's index again at every step (`[22, 22, 22, 22, 22]`, where the same data times 1e8 give
  `[22, 4, 17]`), and `summary_stats` gave NaN for `rsd` and `rsd_classical`. The outlier screening of `PCA` and `PLS`
  and the `detect_outliers` and `robust_summary_stats` tools rest on these two. Also, in any units:
  - With `robust_variant=True` and more than half of the values equal, each outlier is found once, the furthest
    first; the first by position was returned at every step.
  - A value that differs from the others by rounding error alone (`0.1 + 0.2` among values of 0.3) is no longer an
    outlier (#1972).
