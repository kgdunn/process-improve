- **A `"sobol"` or `"halton"` design leaves out a factor with a `min_when_used` (#1259).** The sequence
  was mapped straight onto the box, so no point sat at 0: the runs between 0 and the minimum were
  dropped, and every run used every such factor (0 of 16 left one out). The lower half of such a
  factor's axis now leaves it out and the upper half spreads it from its minimum to its high end, as
  the region's uniform sampler does, so it is left out in about half of the runs before the constraints
  act. A factor a `count_nonzero` limit counts is treated the same way. This holds for a box; a
  mixture's components are placed as before. A run the sequence repeats, as at the corner where every
  factor is left out, is kept once.
