- **Parallel analysis keeps more components on small tables.** `PCA.parallel_analysis` scales `X` to unit
  variances by default, but compared its eigenvalues with those of random tables that were not scaled, which
  spread wider. The threshold was too high: 2.24 where it is 1.94 for the first component of 30 rows by 6
  columns. The random tables are now scaled as `X` is, so a table of noise keeps a component one time in twenty,
  as the 95% quantile says (it was one in a thousand), and a real component is found more often: two components
  in 20 rows by 8 columns were counted right in 79% of the tables, up from 52%. The difference fades with more
  rows. `PCA.select_n_components(return_consensus=True)` reports the new count. The `"permutation"` surrogate
  and `scale=False` are as they were (#1978).
