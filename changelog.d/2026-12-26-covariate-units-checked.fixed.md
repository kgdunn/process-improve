- **`covariate_design` says which covariate of which unit it cannot use.** One empty cell in a numeric
  covariate ended in "SVD did not converge", and a missing label counted as a level of its own. Both
  are now refused with the covariate and the units named, and so is a numeric covariate that is
  the same for every unit. A list of units with nothing measured on them, which was refused with a message on
  `n_runs`, gives the design of the factors alone.
