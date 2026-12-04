- **A definitive screening design with one numeric factor keeps its fold-over pair at the center** (#1631). Its
  own center runs are now found by their place in the construction, not by their settings, so the pair with the
  numeric factor at 0 is no longer taken for center runs. With `n_replicates=2` and two categorical factors the
  design has 18 runs, not 16; `n_center_points` counts the design's own 2 center runs, not 4; and in blocks the
  design is blocked by its fold-over pairs, as one with more numeric factors is.
