- `generate_design(design_type="alias_optimal")` scores every design of the candidates when
  they are few enough to score in about a second, and the design is not in blocks, so the least
  aliased design it returns is exact. Three factors on three levels in five runs at
  `min_d_efficiency=0.5` stopped at `tr(A'A)` = 0.47 at 7 seeds of 10, where 6 designs reach 0
  (#1653).
