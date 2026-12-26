- **A central composite design in blocks is blocked orthogonally, as its `alpha_rule` says.** The default three center
  runs put one with the cube, which two cube blocks cannot share, so `generate_design(..., "ccd", n_blocks=3)` had
  squares correlated with its blocks under `alpha_rule: "orthogonal_blocks"`. Without `alpha`, the cube now takes the
  number of center runs nearest to half that its blocks can share: one in each of the three blocks, for the same number
  of runs and another axial distance (1.67 in place of 1.89 for three factors). Six center runs are two in each block.
  `metadata["blocking"]["orthogonal"]` is also False now when the blocks confound a two-factor interaction.
