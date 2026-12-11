- `generate_design(design_type="alias_optimal")` on 17 or more two-level factors no longer keeps its runs to
  the sample of the grid that is too large to list. A run now moves along one factor at a time to any point of
  the grid, and those points are made as the search reaches them. Eighteen factors in 26 runs take 13 s in
  place of 267 s, and twenty factors in 28 runs take 10 s in place of 404 s; the designs found are less
  aliased (`tr(A'A)` 111.2 in place of 113.5 and 145.5 in place of 153.8). A design in blocks still keeps
  to the sample (#1653).
