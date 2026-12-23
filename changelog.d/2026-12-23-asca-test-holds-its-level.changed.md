- **The ASCA permutation test and VASCA reject at the rate they state.** On a table of noise from a 2 x 3 design
  with two runs per combination, `ASCA.permutation_test` called each term real 17% to 20% of the time at a stated
  5%, and `ASCA.vasca` 13%. The rows it permuted were the term's effect plus the residuals of the fit, which have
  fewer degrees of freedom than there are rows, so the permuted sums of squares were too small. Both now permute
  what the other terms leave of the response, in the coordinates that are free to vary (Huh and Jhun, 2001), and
  reject noise 5% of the time (VASCA, which corrects for its several tests, 3%). P-values rise, most on small
  designs: an effect of 1.5 noise standard deviations is still found 88% to 96% of the time. A design with no
  degrees of freedom left for the residual gives every term a p-value of 1 (#1978).
