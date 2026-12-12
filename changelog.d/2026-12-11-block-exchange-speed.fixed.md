- The exchange that splits a design into blocks (`generate_design(..., n_blocks=...)` when the blocks cannot
  come from the design's own generators, and `augment_design(..., "add_blocks")`) screens the swaps of a run
  with every other run from one inverse, and scores afresh only those that may gain, where it re-centred the
  design and took a fresh determinant for every swap. The swaps kept are those it kept before, so the blocks
  are the same, and 50 factors in 128 runs in 32 blocks take about 1 s in place of 27 s. While the centred
  design is singular or nearly so, every swap is still scored afresh (#1593).
