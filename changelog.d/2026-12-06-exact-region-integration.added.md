- **The exact average prediction variance over a mixture or a constrained region.**
  `evaluate_design(..., integration="exact")` now integrates over a `DesignRegion` with
  straight limits: a mixture (the simplex, or what the components' bounds and linear
  constraints leave of it), a box with linear constraints, and a mixture with process
  factors. The region is cut into simplices and each takes a quadrature rule that is exact
  for polynomials (Grundmann and Moeller, 1978), so the average is exact for a model of
  degree up to four and no longer depends on the sample's seed. The model's degree is read
  from its formula, and the smallest rule that is exact for it is used: a mixture with
  upper bounds on up to seven components takes under a second. For the six-blend lattice
  at each of three levels of a categorical factor it is 37/90 = 0.411111, where the sample
  gave 0.4107 to 0.4112. It was sampled before, with a note. It is still sampled, and the
  note says why, for a curved constraint, a rule on a categorical factor, a factor that can
  be left out, a formula that is no polynomial of degree four or less, a region of seven
  or more dimensions that is no simplex, or a quadrature of more than 250,000 points. `DesignRegion.quadrature` gives the points and weights
  (#1568).
