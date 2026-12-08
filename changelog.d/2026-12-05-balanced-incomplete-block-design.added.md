- **`balanced_incomplete_block_design`: construct a BIBD, not only analyse one.** Give the number of
  treatments and the block size, and optionally the number of blocks; the default is the fewest
  blocks the constructions give. The necessary conditions are checked first and a failure names the
  condition; the Bruck-Ryser-Chowla test (for an odd number of treatments too) and Hall and Connor's
  theorem then rule out designs that meet them but cannot exist, such as 15 treatments in 21 blocks
  of 5. The blocks come from every k-subset, complements, the affine and projective planes over a
  finite field, or a difference family found by search (cyclic, 1-rotational, or Bose's mixed
  differences, with no block repeated), or a symmetric design less one block and its treatments (a
  residual design). Every design is checked before it is returned. `balanced_positions=True` orders
  each block so that each treatment is equally often in each position, a Youden square when there
  are as many blocks as treatments. The treatment labels, the block order and the order within each
  block (or of the positions) are randomized, and the runs feed `bibd_analysis` directly. The six
  BIBDs in the reference catalogue are made again up to a relabelling. Of the 54 sets of sizes with
  k from 3 to a/2 and r at most 10 that meet the necessary conditions, 40 are built and the two
  theorems show that 8 others do not exist; 25 treatments in blocks of 4 and 41 in blocks of 5, each pair once, come from
  stored base blocks that the bounded search misses
  ([#1550](https://github.com/kgdunn/process-improve/issues/1550),
  [#1644](https://github.com/kgdunn/process-improve/issues/1644)).
