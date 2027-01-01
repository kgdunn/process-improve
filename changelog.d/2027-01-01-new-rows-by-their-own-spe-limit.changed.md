- **New rows are judged by the SPE limit for new rows.** The limit for the rows a model was fitted to is too low for
  rows it has not seen. It is replaced by that of `spe_limit(judged_rows="new")` in the tools `pca_predict` and
  `pls_predict`, in the inversions of `PLS` and `TPLS` (an input to search for is a new row, and the SPE constraint was
  tighter than its level), in `MidCourseCorrector` (with 30 simulated batches, 14 to 22% of good new batches failed its
  95% gate and were not corrected; 3 to 7% do now), and for the rows left out of a model of the multivariate
  workbench, whose limits have a new entry, `"SPE new rows"`. The multivariate page draws it as it does the T² limits.
  The limits are higher, so fewer new rows are flagged. Parameters saved by an earlier `fit_pca` or `fit_pls` lack the
  training rows' T², in the new entry `t2_values`, and still give the former limit. `spe_limit` keeps its default,
  `judged_rows="fitted"` (#1971).
