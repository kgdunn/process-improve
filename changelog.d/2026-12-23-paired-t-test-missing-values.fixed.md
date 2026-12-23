- **`ttest_paired_from_df` keeps each subject with itself when values are missing.** It left out the rows with a
  missing value first, and then paired what was left by its order. One value missing in each group, of different
  subjects, paired every subject between the two with another one, with no warning: six subjects who each rose by
  about 1 gave a mean difference of +4.98 (p = 0.11), where the four complete pairs give -1.05 (p = 0.0005). A pair with
  a value missing on either side is now left out of that comparison, and of its counts and averages. The function
  raises a `ValueError` when it cannot tell the pairs: when a row has no group label, or when two groups differ in
  their number of rows, those with a missing value included. The docstring says that the order of the rows makes the
  pairs, so do not drop rows with a missing value before the call. The `ttest_paired_samples` tool was right (#1972).
