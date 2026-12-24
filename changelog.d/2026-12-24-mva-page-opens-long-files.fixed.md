- **The multivariate page's data table opens on a long file.** A file of 130,000 rows stopped with "Maximum call
  stack size exceeded" (Chromium and Node.js), because the smallest and largest value of a column were found with
  each value as an argument of one call. The table now opens on 1,000,000 rows; the charts of so many rows are
  slow to draw (#1976).
