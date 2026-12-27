- **The worked Dunnett comparison has the right cutoff.** The sensory panel page gave a two-sided critical value of 2.18
  and a cutoff of 1.16 for four treatments against a control on 30 degrees of freedom. They are 2.58 and 1.38. Its
  conclusions do not change.
- **The memory rule for a PCA or PLS fit is 8 to 10 times the size of the data.** `docs/scaling.rst` said 2 to 4 times.
  A matrix of 0.8 GB needs 6 to 8 GB, not 2 to 3 GB.
- **The batch simulator page gives the interaction in the quality variance.** On the page's own call it is 15% of the
  variance and belongs to none of the three causes the page splits it into.
- **The reference on unequal assessor variance is the paper its DOI names.** The page on panel diagnostics and the
  docstring gave other co-authors, another title and another volume.
- **`SKLEARN_COMPATIBILITY.md` describes version 2.9.0.** `PLS.fit` takes `sample_weight`, `MBPLS.predict` returns a
  DataFrame, and the counts of scikit-learn's own checks are current: PLS passes 45 of 65. The list of closed issues is
  gone.
- **The README's one-line answers are what the calls give.** The control-chart row makes a Shewhart chart and reads the
  points outside its limits, the batch row is about a complete batch, and the LDPE data are called simulated.
- **The README and the architecture page no longer name a Theil-Sen estimator, peak finding or an area under a curve.**
  The regression and bivariate modules have none of them. The control-chart notebook says how the two Holt-Winters
  constants are chosen: they are not 0.5 by default.
- **The API reference lists the public names it left out.** `OPLS`, `AdaptivePCA`, `AdaptivePLS`, `spe_contributions`,
  `t2_contributions`, the T2, SPE and score limits, `fill_gaps`, `smooth_trajectories`, the variance-component functions
  and the univariate tools were missing, and `chemistry` and `review` had no page.
