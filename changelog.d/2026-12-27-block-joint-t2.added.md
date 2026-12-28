- **`block_joint_t2(name)` on `MBPCA` and `MBPLS`: Hotelling's T² of one block's scores.** `block_hotellings_t2_` adds
  up the squared block scores, each divided by its own variance. The scores of one block are correlated from component
  to component, so that sum is not Hotelling's T²: in simulations with 3 components, 1.1% to 1.7% of the rows in
  control lie beyond the 99% limit, against 1% for the new method, which counts the correlations. The numbers of
  `block_hotellings_t2_` do not change, and its docstring now says what it is.
