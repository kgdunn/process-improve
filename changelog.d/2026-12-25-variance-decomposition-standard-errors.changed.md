- **The simulator's `variance_decomposition` says how well it knows each fraction.** The interaction residual was mostly
  sampling error: with 150 batches, the default of the tool `decompose_batch_quality_variance`, it was 42%, 35%, -6%,
  -6% and 19% of the variance for seeds 0 to 4, against about 15% in the long run. The four campaigns now run on the
  same batches, which halves that error, so the numbers for a given seed change. The result has a new column (in the
  tool, a new key), `pct_of_total_se`, the standard error of each percentage: about 10 points for the residual with 150
  batches (#1984).
