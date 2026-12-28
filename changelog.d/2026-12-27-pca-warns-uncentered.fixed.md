- **`PCA` and `OPLS(scale=False)` warn of data that were never centered, as `PLS(scale=False)` does.** Neither centers
  such a block, so its first component is the mean: raw data with column means of 100, 50, 10, 5 and 0 and a spread of
  1 gave an R² of 0.9998 with no warning, where the centered block gives 0.41. The fit is the same; an
  `UncenteredDataWarning` names the columns. A `PCA` that another routine of the package fits is not judged, and a
  caller who fits un-centered data on purpose can filter that category.
