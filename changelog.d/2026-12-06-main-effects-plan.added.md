- **Main-effects plans for factors of any level counts.**
  `generate_design(..., design_type="main_effects_plan")` gives factors with different
  numbers of levels (two-level factors beside a supplier of four and a grade of six) a design
  in which every two factors show each combination of their levels equally often, an
  orthogonal array, in `budget` runs or the fewest in which that can be. One 4-level, one
  6-level and eleven 2-level factors are orthogonal in 24 runs, with a main-effects
  D-efficiency of 100 where the D-optimal design reaches 97. Where no orthogonal array is
  found, the design has the least total chi-square between its columns that the search of
  Xu (2002) reaches, and `metadata["orthogonal"]`, `metadata["chi_square"]` and
  `metadata["pairs_not_orthogonal"]` say what was reached. `metadata["chi_square_lower_bound"]`
  is the least total that any design of that size can have: a design that reaches it is
  proven to be the nearest to orthogonal. `pairwise_chi_square`, `least_chi_square` and
  `least_runs` in `process_improve.experiments.designs_main_effects` give the measure for
  any design, the bound, and the fewest runs for a set of level counts. The `generate_design`
  tool takes the new type (#1594).
