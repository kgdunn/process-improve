- **`detect_outliers` of `PCA` and `PLS` lists outliers, not every row above a limit.** About 5% of the rows of clean
  data lie above a 95% limit, and the method listed every row above either limit, so it returned 9 to 11% of the rows
  of clean data and hardly ever an empty list. `conf_level` is now the level of the whole list: at 0.95 it is empty in
  about 95% of data sets with no outlier and noise close to normal (92 to 98% in simulations of 3 to 1,000 rows),
  whatever the number of rows. T² is
  judged by its limit for fitted rows at a level that allows for the number of rows. SPE is judged by the generalized
  ESD test on its large side, after the power transformation of Jackson and Mudholkar (1979), so outliers do not hide
  each other. A small T² is no longer an outlier. The limits and the severity reported with each outlier are as
  before. Fewer rows are listed: a row just above a 95% limit no longer is, and `spe_plot`, `t2_plot` and the limits still
  show it. The tools `fit_pca` and `detect_multivariate_outliers` follow (#1971).
