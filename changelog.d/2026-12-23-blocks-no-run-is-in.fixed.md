- **`analyze_experiment` leaves out a block that no run is in.** With `C(Block)` in the model and `Block` a pandas
  category that keeps a block filtered out of the runs, the empty block was a column of zeros: the fit lost a rank,
  and a warning said that a term was not estimable.
