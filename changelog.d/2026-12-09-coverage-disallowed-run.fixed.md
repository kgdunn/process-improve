- `combination_coverage` no longer counts a combination that no allowed run can hold when a run of the design that
  holds a disallowed combination holds it. The result no longer depends on how the disallowed cells are written: a
  level alone, a rule, or the same cells as combinations of more factors than `strength` now give the same fraction.
