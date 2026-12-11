- `design_type="audze_eglais"` is faster for large designs (#1819): five factors in 500 runs take 32 s in
  place of 87 s, with the same runs. The exchanges keep a table of each sample point's energy against the
  runs a block of the sample at a time, and the continuous search builds its gradient a factor at a time. In
  one factor the gradient is summed in another order, and a design can differ from before in the seventh
  significant digit.
