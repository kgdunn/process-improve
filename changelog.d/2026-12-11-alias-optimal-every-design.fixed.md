- `generate_design(design_type="alias_optimal")` scores every design of the candidates when
  they are few enough to score in about a second, and the design is not in blocks, so the least
  aliased design it returns is exact. Three factors on three levels in five runs at
  `min_d_efficiency=0.5` stopped at `tr(A'A)` = 0.47 at 7 seeds of 10, where 6 designs reach 0
  (#1653).
- At a floor near zero (`min_d_efficiency=1e-6`), a design that cannot estimate the model could
  pass the floor, as `slogdet` can give a singular matrix a positive sign and a log det near -35.
  Its meaningless `tr(A'A)` was then returned as the least, and the exchange of two runs at once
  never stopped. Such designs are now left out.
- `metadata["alias_sum_of_squares_of_d_optimal"]` is the least `tr(A'A)` of the D-optimal
  designs found, as a D-optimal design is seldom unique; it was that of the first one found, and
  can now be lower.
