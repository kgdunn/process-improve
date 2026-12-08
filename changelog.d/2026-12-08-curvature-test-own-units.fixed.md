- **The curvature test with factors in their own units.** `analyze_experiment` with
  `analysis_type="curvature_test"` answered `No center points in design.` for a design given in the
  factors' own units, although it had center runs: the test looked for runs at 0 and at -1 or +1. When
  the runs as given have none, it now looks for them where the effects and coefficients of the same call
  code the factors (the `coding` ranges, or else each factor's own low and high), so a center run is one
  at the midpoint of every factor. A central composite design in its own units still needs `coding`
  ranges at the two-level settings, since its axial runs are each factor's low and high (#1678).
