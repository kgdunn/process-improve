- **The component selectors refuse a setting out of range** with a `ValueError` that names it. `n_simulations=0` in
  `PCA.parallel_analysis` ended in an `IndexError` inside NumPy, and `stability_threshold=7` in
  `PLS.select_n_components` called every choice unstable. Now `stability_threshold` and `min_q2_increase` must lie in
  [0, 1], and the `alpha` of `PLS.select_n_components` strictly between 0 and 1. `n_simulations`, the `ekf_max_iter`
  of `PCA.select_n_components` and the `n_inner_repeats` of `PLS.nested_cv` must be at least 1. The `n_perm` of
  `check_predictive_signal` and `count_discoveries_under_null`, and the `top_n` of `class_enrichment`, must be whole
  numbers: 2.5 was read as 2 (#1978).
