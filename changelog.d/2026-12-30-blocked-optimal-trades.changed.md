- `design_type="d_optimal"`, `"a_optimal"` and `"i_optimal"` with `n_blocks` are faster, with the same designs: the
  search tried each trade of two runs between their blocks one at a time, with a determinant or a solve of the whole
  `X'X` for each. It now scores all the trades at once, each from the four rows of `X` that it changes. A quadratic
  I-optimal design for five factors in 4 blocks of 9 runs takes 2.3 s in place of 18.1 s, and the D-optimal design in 3
  blocks of 9 runs takes 0.5 s in place of 1.4 s. The same `random_state` gives the same design as before.
