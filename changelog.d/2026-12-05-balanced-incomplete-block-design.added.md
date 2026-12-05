- **`balanced_incomplete_block_design`: construct a BIBD, not only analyse one.** Give the number of
  treatments and the block size, and optionally the number of blocks; the default is the fewest blocks
  the constructions give. The necessary conditions are checked first and a failure names the condition;
  the Bruck-Ryser-Chowla test (for an odd number of treatments too) and Hall and Connor's theorem then
  rule out designs that meet them but cannot exist, such as 15 treatments in 21 blocks of 5. The blocks
  come from every k-subset, complements, the affine and projective planes over a finite field, or a
  difference family found by search (cyclic, 1-rotational, or Bose's mixed differences, with no block
  repeated). Every design is checked before it is returned; the treatment labels, the block order and the
  order within each block are randomized, and the runs feed `bibd_analysis` directly. The six BIBDs in the
  reference catalogue are made again up to a relabelling, and 37 of the 52 parameter sets with r at most
  10 that pass the necessary conditions are built; 6 of the others provably do not exist
  ([#1550](https://github.com/kgdunn/process-improve/issues/1550)).
