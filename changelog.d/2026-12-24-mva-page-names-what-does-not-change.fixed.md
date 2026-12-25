- **"Why are these rows different?" says when a difference is not defined.** For a valve at 0 in 20 rows and at 1 in
  the 5 selected ones, the multivariate page read "valve contributes most: its average is 0.0 standard deviations
  above the rest's". It now says that the valve does not change in the other rows, so the difference in standard
  deviations is not defined, and gives the difference in the valve's own units, 1; the table has that column too.
  In Python code, `Fit.explain_group` returned 6e16 standard deviations in place of NaN when the constant value
  was one such as 0.1, whose copies have a standard deviation of rounding error (#1976).
