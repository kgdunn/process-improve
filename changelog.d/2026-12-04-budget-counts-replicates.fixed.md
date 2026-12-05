- `generate_design`'s `budget` is now the most runs of the finished design for every design type, as documented.
  The DSD, OMARS, optimal, mixture, space-filling and supersaturated designs built each replicate to the whole
  budget, so `n_replicates=2` with `budget=30` gave up to 60 runs; each replicate is now built for
  `(budget - center runs made once) // n_replicates` runs. A DSD's budget also counts the center runs given in
  `n_center_points` and the center runs its blocks take: when they push it over the budget, the DSD is built one
  size smaller. An automatically chosen D-optimal design counts the replicates. A finished design with more runs
  than `budget` raises `ValueError` (#1636).
