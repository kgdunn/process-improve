- **RMSECV with missing cells in Y.** `PLS.select_n_components` and `MBPLS.select_n_components` divided the
  prediction error sum of squares by every held-out Y cell, the missing ones included, so RMSECV came out too
  small: a response with half of its cells missing read 1.86 where the error of the observed cells is 2.63. Both
  now divide by the cells they judged. A fold in which no response was observed (one row held out at a time, say)
  counted as a fold with no error; it now has no error, NaN, and the `"1se"` rule and `compare_cv_criteria` pass
  over it. With a complete Y, no number changes (#1978).
