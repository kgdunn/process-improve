- **The L1 median under `PRM` does not depend on the units of the data.** The tolerance of `l1_median`
  (`process_improve.multivariate._robust`) was a length of 1e-8 in those units: called on a 40-row example in units of
  1e-9 it returned the median of each column, its starting point, 0.12 from the L1 median in the first units. The
  tolerance is now a fraction of the rows' spread. `PRM` already handed it rows in units of their own spread, and a fit
  of the LDPE data moves by less than 1e-7 standard deviations of a score.
