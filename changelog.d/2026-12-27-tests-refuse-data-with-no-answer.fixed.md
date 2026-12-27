- **The classical tests say what is wrong with data that have no answer.** `ttest_one_sample`, `ztest`, `rank_sum_test`
  and `autocorrelation` failed with "float division by zero" on a constant or an empty sample; now a `ValueError` names
  the sample. `bartlett_test` returned a p-value of 0 when a group had no spread, and `randomization_test` returned one
  of 0 for an empty group or a missing value; both now raise a `ValueError`. Values that all equal 0.1 are now seen as
  constant: their rounding error gave `ttest_one_sample` a t-value of 1e16 (#1972).
- **`autocorrelation` takes a lag of any integer type**, such as NumPy's; `np.int64(1)` failed with a `TypeError`
  (#1972).
