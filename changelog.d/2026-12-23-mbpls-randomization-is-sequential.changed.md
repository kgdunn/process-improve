- **`randomization_test_mbpls` tests each component on what the ones before it leave.** The second component was
  compared with the second component of a permuted Y, which is weaker than the best that chance finds in what the
  first leaves, so a component of noise was called significant too often: 7% to 39% of the time at a stated 5%,
  the most where the first component is weak in X. Each component is now fitted to permuted rows of the deflated
  Y, and one of noise is flagged at most 5% of the time. The first component's risk is as it was; those of later
  components rise. The test also no longer refits the whole model for each permutation (#1978).
