- **The curvature test with factors in their own units.** `analyze_experiment` with
  `analysis_type="curvature_test"` answered `No center points in design.` for a design given in the
  factors' own units, although it had center runs: the test looked for runs at 0 and at -1 or +1. It now
  codes the factors first, from the `coding` ranges or else each factor's own low and high, as the
  effects and coefficients of the same call do, so a center run is one at the midpoint of every factor
  (#1678).
