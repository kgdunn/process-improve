- `generate_design(..., design_type="three_level_screening")` builds Xu, Cheng and Wu's (2004) 27-run
  screening design in up to 13 three-level factors, as Box and Draper print it in Table 15.10 (#788).
  Every pair of its columns is balanced, and any five of its factors fit the full quadratic model; the
  design's metadata gives that number as `quadratic_projection`. In blocks it is counted again with a
  mean for each block, with a `UserWarning` when the blocks lower it. It takes no center runs. The
  reference catalogue checks the design run for run.
