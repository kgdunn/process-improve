- `generate_design(design_type="plackett_burman", budget=...)` now builds the largest Plackett-Burman design
  that fits the budget, once center runs and replicates are counted: a multiple of 4 runs, at most the half
  fraction and 256 runs, with a `UserWarning` when that is fewer runs than the budget leaves. Six factors were
  always held to 8 runs, whose main effects are aliased completely with two-factor interactions; 12 runs alias
  each with |r| = 1/3 (#1586).
