- **The descriptions of six tools say what the code does.** `detect_outliers` runs the classical test by default, not
  the robust variant, and its `alpha` is the level of the whole test. `control_chart` does not read `style` for the
  Holt-Winters chart, the default. `analyze_experiment` takes the response in `design_matrix` only, and takes no
  `sigma`, which `evaluate_design` and `visualize_doe` said it would be given. `trade_off_table` takes 2 runs too.
- **`normality_test` and `process_capability` no longer state what they did not find.** Eight equal values were said to
  give "evidence that the data are NOT normally distributed (p=nan)"; the text now says that they cannot be tested. A
  Cpk below 1 was said to mean out-of-specification output; it says that the nearer limit is within three standard
  deviations of the center. The numbers are as before.
