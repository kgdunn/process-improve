- `generate_design(..., design_type="alias_optimal")` searches a grid too large for the row exchange by coordinate
  exchange: a run moves along one factor at a time, so fourteen two-level factors in 20 runs take seconds rather than
  about a minute. This applies where the row exchange could not run five starts in its time budget (from twelve
  two-level factors in 20 runs, for instance) and no constraint removes points of the grid; there a given seed can give
  a different design than before, more or less aliased (#1653).
