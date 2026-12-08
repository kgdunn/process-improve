- **The `generate_design` tool takes every argument of `generate_design`.** A tool call could not pass
  `potential_terms` or `tau` (Bayesian D-optimal designs), `alias_terms` or `min_d_efficiency`
  (alias-optimal designs), `theta` (maximum-entropy and IMSE designs) or `block_generators`, so it got
  the defaults. It now passes all six, and refuses `tau` without `potential_terms` and `min_d_efficiency`
  without `design_type="alias_optimal"`, which the design would ignore. A test fails when `generate_design`
  gains an argument the tool lacks. `backend` is left out, as `backend="pyoptex"` is deprecated (#1653).
