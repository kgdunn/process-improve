- `generate_design(..., design_type="alias_optimal")` searches a large grid by coordinate exchange: a run moves
  along one factor at a time, so fourteen two-level factors in 20 runs take seconds rather than about a minute.
  From about ten factors a given seed can give a different design than before, more or less aliased (#1653).
