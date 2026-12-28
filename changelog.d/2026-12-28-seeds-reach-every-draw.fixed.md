- **A batch plot no longer reseeds Python's `random` module.** `plot_all_batches_per_tag` and `colors_per_batch_id`
  called `random.seed(13)`, so a user's own `random` draws were the same after every plot. They now shuffle their
  colors with a generator of their own; the colors are the same (#1977).
- **The blocks of a replicated split-plot design follow `random_state`.** `generate_design` with `hard_to_change`,
  `n_replicates` and `n_blocks` drew the blocks from an unseeded generator, so the same `random_state` gave other
  blocks in each call. The same seed now gives the same blocks (#1977).
- **More functions refuse a `random_state` that is not an int, a `numpy.random.Generator` or `None`.** They are
  `PCA.select_n_components`, `PCA.parallel_analysis`, `PLS.select_n_components` (the randomization rule),
  `PLS.cross_validate` (the bootstrap), `point_exchange`, `stability_selection` (its `seed`),
  `find_predictive_descriptors`, `permutation_column_null` and `tietjen_moore_test`. They took `True`, a list of
  ints, a `SeedSequence`, a `BitGenerator` or a `RandomState`, and now raise a `TypeError`; pass
  `numpy.random.default_rng(...)` of it instead. The results of a valid seed do not change (#1977).
