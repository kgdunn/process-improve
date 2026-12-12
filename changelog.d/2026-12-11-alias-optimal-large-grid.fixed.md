- `generate_design(design_type="alias_optimal")` on a grid too large to list (past 100,000 points, such as
  17 or more two-level factors) no longer keeps its runs to a sample of the grid, once one row exchange over
  the sample would cost five times what all the starts are allowed. A run then moves along one factor at a time,
  and the points it moves to are made as the search reaches them. The points of the orthogonal designs of
  that many runs are held beside the sample, so `min_d_efficiency` is a fraction of an orthogonal design's
  D-efficiency where one exists. Twenty two-level factors in 28 runs take 27 s in place of 404 s, and the
  design is less aliased (`tr(A'A)` 136.9 in place of 153.8). A design in blocks still keeps to the
  sample (#1653).
