- **The batch docstrings say what the functions do.** `batch_dtw`, `resample_to_reference` and their two estimators
  say that the default cubic interpolation can go past the values a batch had, and that `"linear"` cannot. `fill_gaps`
  says that `"linear"` does not read the index and the other methods do, and that the batch models refuse the gaps
  that are left. `find_reference_batch` states its SPE rule, `itakura_band` that it does not limit flat runs, and
  `plot_multitags` lists every setting with a default that works (#1984).
