- **`randomization_test_mbpls` tests the components in sequence.** The second component was compared with the
  second component of a permuted Y, which is weaker than the best that chance finds in what the first leaves, so
  a component of noise was called significant too often: 7% to 39% of the time at a stated 5%, the most
  where the first component is weak in X. Each component is now compared with permuted rows of the Y that the ones
  before it leave, and its risk is the largest of its own and theirs: a component after one that is not
  significant is never significant. The first component's risk is as it was, and where Y has nothing to do with X
  the rate of calling any component real is that of the first. After a real component, the first component of
  noise is called significant a little more often than stated: 6% to 8% of the time at 5% in simulated tables of 12
  to 40 rows, here and for `cov_perm_p` below. The test is cautious after a first component that
  is weak in X, and can miss a real one there. It also no longer refits the whole model for each permutation
  (#1978).
- **`cov_perm_p` of `PLS.compare_cv_criteria` never falls from one component to the next.** It was reported for
  each component on its own, and on 20 rows of 60 columns a third component of noise had a p-value of 0.05 or
  less in 42% of the tables. It is now the largest of the p-values up to that component. The recommendation, which
  already stopped at the first component that failed, is as it was (#1978).
