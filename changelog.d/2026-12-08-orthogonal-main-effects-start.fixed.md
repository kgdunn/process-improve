- **Optimal designs for main effects in two-level factors reach the orthogonal design.** The candidate
  exchange could miss it: `generate_design(design_type="d_optimal")` gave 12 factors in 16 runs a
  D-efficiency of 96.8% to 97.8%, and 8 factors in 12 runs 97.25% at one seed in five. Over the whole box
  (no constraints, fixed runs, candidate set or blocks), the exchange's design is now compared with the
  orthogonal design from a Hadamard matrix of the run count (up to 512 runs), and the better one is kept
  for the requested criterion. Both cases now reach 100%, as do the A- and E-optimal designs of 8 factors
  in 12 runs, which the exchange missed at every seed tried. A design the exchange found as good is kept
  unchanged (#1652).
