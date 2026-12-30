- `design_type="d_optimal"`, `"a_optimal"` and `"i_optimal"` with `n_blocks` are faster, with the same designs: the
  search tried each trade of two runs between their blocks one at a time, with a determinant or a solve of the whole
  `X'X` for each. It now scores all the trades at once, each from the four rows of `X` that it changes. A quadratic
  I-optimal design for five factors in 4 blocks of 9 runs takes 3.6 s in place of 36.6 s, and the D-optimal design in 3
  blocks of 9 runs takes 0.9 s in place of 2.8 s. The same `random_state` gives the same design as before.
