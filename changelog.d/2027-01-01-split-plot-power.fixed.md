- **The power of a factor in a split-plot design is that of a test against its own error.** With `random_effects`,
  `evaluate_design` tested every factor on the residual degrees of freedom of the runs, so the power of a whole-plot
  factor came out about twice too high: with 4 whole plots of 4 runs it was 0.38, and the F test between the whole
  plots has 0.19 (the REML test of `analyze_experiment` 0.15; with 6 whole plots or more the two agree). Each
  test now has its own degrees of freedom, Satterthwaite's at the variance ratios given: 2 for the whole-plot
  factor of that design and 10 for the others, not 12 for all. So do `replicates_for_power`, `screening_power`,
  `compare_designs` for a design that records its ratios, the power curve plot and the tools. Powers of split-plot,
  split-split-plot and strip-plot designs are lower than before, most of all those of the hard-to-change factors. A
  factor that uses up the whole plots has a power of `None` and a note: no error is left to test it against.
  `residual_df` is still that of the runs, and designs with independent runs are as before (#1979).
