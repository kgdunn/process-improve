- `nonlinear_design` and its agent tool take `constraints`, inequalities between the factors in their own units
  as for `generate_design`. Every chosen run keeps to them; `fixed_runs` need not, and the model must still be
  defined over the whole of the factors' ranges. `d_efficiency_lower_bound` is computed over the region the
  constraints leave ([#1555](https://github.com/kgdunn/process-improve/issues/1555)).
