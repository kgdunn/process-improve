- **A blocked definitive screening design keeps its fold-over pairs together.**
  `generate_design(..., design_type="dsd", n_blocks=...)` split the finished design by a general exchange that
  saw only the factors' columns. For some seeds it put both center runs in one block and split fold-over
  pairs across blocks, which left the block correlated with a fake factor (|r| = 0.88 for six factors in 18
  runs, `random_state` 3 or 10): a difference between blocks then entered the error estimate that the fake
  factors exist to give. A design of numeric factors built from a conference matrix is now blocked as Jones
  and Nachtsheim (2016) block it: each run and its mirror image share a block, and the center runs are
  shared out, one to a block. The blocks are then orthogonal to every main effect and every fake factor, for
  every seed (`metadata["blocking"]["method"]` is `"foldover_pairs"`). Without `n_center_points` such a
  design takes a center run for each block, 14 runs for six factors in two blocks where it had 13: with
  fewer, the squares cannot all be estimated beside the blocks. More blocks than fold-over pairs are refused.
  The warning that a design leaves `analyze_omars` no degrees of freedom for error now counts the blocks,
  which that analysis fits. A design with a categorical factor, and the 2011 designs for an odd number of
  factors, are blocked by exchange as before.
