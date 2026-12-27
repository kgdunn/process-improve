- **The docstring of `permutation_column_null` says what its band is.** Its null columns are shuffled copies of the
  descriptors, not knockoffs, so they give no control of the false-discovery rate. It is a screen and not a test at the
  level `1 - quantile`: with no relationship at all, about 6% to 8% of the descriptors had a VIP above the 95%
  quantile (12 to 20 products, 3 to 30 descriptors, 50 runs, two components). The names of the arguments and of the
  results stay (#1983).
