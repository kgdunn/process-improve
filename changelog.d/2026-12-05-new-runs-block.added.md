- `augment_design(..., new_runs_block=True)` puts the new runs of any augmentation that adds runs in a block of
  their own, as runs made later usually are, with a `Block` column. The explanation names the model terms the
  blocks are confounded with, from the rank the model loses once the blocks join it, and warns when a term
  cannot be told apart from a shift between blocks (center runs alone in a block take the curvature with
  them); it gives |r| for terms only correlated with the blocks. A fold-over or semifold also names the
  defining words confounded with the block. `"add_runs_optimal"` chooses its runs with the block effects in the
  model. `"upgrade_to_rsm"` blocks its two stages by default, as before, and `new_runs_block=False` now turns
  that off (#1585).
