- **`tukey_hsd` and `compare_products` compare products on means adjusted for the panelists.** The error had the
  panelists' levels removed and the means had not, so a product that high scorers missed was called different from
  products identical to it: with three identical products and the four highest of 12 panelists missing one, some pair was
  rejected in 98% of 1,500 simulated panels, and now in 5%. Differences, standard errors, intervals and letters now come
  from the one fitted model. A complete panel gives the numbers it gave before. The `means` table keeps `mean` and has a
  new column, `adjusted_mean`, by which the letters are ordered. Two products scored by separate groups of panelists
  cannot be compared: their row is NaN, and `reject` is False. `dunnett_vs_control` is as it was: its `meandiff` is the
  difference of the plain means, not of the adjusted means that `tukey_hsd` compares.
