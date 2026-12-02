- **`analyze_omars` fits the blocks of a blocked design.** The staged analysis had no notion of blocks, so a
  difference between blocks went where the design put it: into the error, which hid the main effects, or
  into the second-order space, where it was found as an interaction. On an 18-run definitive screening
  design of six factors in two blocks, with a block difference of 25 times sigma, it found no main effect
  and one interaction that was not there. A `Block` column of the design, or the new `blocks=` argument, is
  now fitted as a fixed effect: the blocks are part of the full model that gives the error, and the
  second-order tests and search work on what the second-order terms add beside the blocks. No result changes
  when every response of one block is shifted by a constant. The structure check and its warning now also
  cover main effects that are not orthogonal to the blocks. A design whose only repeated runs are one center
  run in each block has no degrees of freedom for error once the blocks are fitted, and returns
  `success=False` with that reason. The `analyze_omars` tool reads the `Block` column the same way.
