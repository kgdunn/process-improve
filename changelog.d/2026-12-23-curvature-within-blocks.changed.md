- **The curvature test no longer reads a shift between blocks as curvature.**
  `analyze_experiment(analysis_type="curvature_test")` took the mean of all the corner runs less that of all the
  center runs. In a composite design run in two blocks, half of the center runs are in the axial block, so half of
  the shift between the blocks was in that difference: with no curvature and a shift of 5 standard deviations, 82% of
  the tests at the 5% level were significant. The two kinds of run are now compared within the blocks, and after the
  factors' own effects, so a lost corner run does not count as curvature either. A `note` says when this makes
  `difference` another number than that of the two means. Nothing changes without blocks in a balanced design, or
  where every block holds the two kinds in the same proportion. When no block holds both, there is an `error` in
  place of a verdict. `recommend_next_step` uses the same test.
