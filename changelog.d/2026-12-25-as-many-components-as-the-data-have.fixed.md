- **`n_components=None` fits every component that wide data have.** Centered data of `N` rows and as many columns or
  more have variance for `N - 1` components, and `PLS(n_components=None)` and `PCA(None, algorithm="nipals")` asked for
  `N` and failed with `NotEnoughVarianceError`, as they did for columns that repeat each other. Both now end with the
  last component there is variance for, 5 for 6 rows of 20 columns. A count above the number of rows or columns, which
  is cut with a warning, ends there too, with a warning that names the count fitted. A count within them that the
  variance does not reach is refused as before, and every fit that succeeded gives the same model (#1986).
