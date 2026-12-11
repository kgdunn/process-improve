- The exchange that splits a design into blocks (`generate_design(..., n_blocks=...)` when the blocks cannot
  come from the design's own generators) scores the swaps of a run with every other run from one inverse,
  where it re-centred the design and took a fresh determinant for each swap. It keeps the same swaps, so the
  blocks are the same, and 50 factors in 128 runs in 32 blocks take 2 s in place of 27 s (#1593).
