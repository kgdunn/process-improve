- `add_doehlert_factor` takes `runs_made`, the `metadata["runs_made"]` of the design the factor is added
  to. It carries the runs of every earlier design of the study into the design with the new factor, held
  at the middle of its range, so a move after the factor is added still finds the runs of the first
  design. Before, only the design just before was carried. `move_doehlert` and `add_doehlert_factor` now
  refuse a `runs_made` with a run that has no setting of a factor (a missing key or NaN), which was
  carried into every later `runs_made`; an empty list is taken as no runs made (#1373).
