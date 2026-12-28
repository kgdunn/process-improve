- The split-plot guide says that a split-plot design is returned in the search's order, which is not randomized, and
  shows how to put the whole plots, and the runs within each, in random order. It lists the variance ratio and the model
  each split-plot entry point assumes by default: 0.5 in `generate_design`, 1.0 in the options of the strip-plot and
  split-split-plot searches and in the cost-aware functions.
- `fit_gaussian_process` says that a nugget of 1e-10 is always added, so the standard error at a run is
  `sqrt(sigma2 * 1e-10)` or somewhat less, not 0, and when it moves `mu` and the predictions.
- `box_behnken_runs` and `omars_anchor_entry` say that their limit of seven factors is that of the table they read.
  `generate_design` builds the published Box-Behnken designs for 9, 10, 11, 12 and 16 factors too.
