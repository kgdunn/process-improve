- **The ASCA test of each term, and VASCA, reject at the rate they state.** On a table of noise from a 2 x 3
  design with two runs per combination, `ASCA.permutation_test` called each term real 17% to 20% of the time at a
  stated 5%, and `ASCA.vasca` 13%. The rows it permuted were the term's effect plus the residuals of the fit, which
  have fewer degrees of freedom than there are rows, so the permuted sums of squares were too small. Both now
  compare the term with random rotations of what the other terms leave of the response (Langsrud, 2005):
  exact for normal errors, and the F test when there is one response. P-values rise, most on small designs; the
  same table and seed give the same ones in any order of the rows. `n_permutations` is now the number of
  rotations. VASCA ranks and tests the variables by what the term adds to the other terms, which on an
  unbalanced design is not the sum of squares of its effect matrix. A design with no degrees of freedom left
  for the residual gives a p-value of 1 (#1978).
