- `add_doehlert_factor` takes `runs_made`, the `metadata["runs_made"]` of the design the factor is added
  to. It carries the runs of every earlier design of the study into the new factor at the middle of its
  range, so a move after the factor is added still finds the runs of the first design. Before, only the
  design just before was carried (#1373).
