- **`ttest_independent` and `ttest_paired` count only the values that are there.** Given a pandas Series with
  missing values, both took the variance from the values present and the number of observations from all rows, so
  the interval was too narrow and the p-value wrong, with no warning. With 4 of 10 differences missing,
  `ttest_paired` at the 5% level rejected a true hypothesis in 14% of simulated samples; it now rejects in 5%. A NumPy
  array with a missing value, which gave NaN, gives the same result as the Series. `ttest_paired` raises when fewer
  than two differences are present. The `_from_df` functions and the tools leave missing values out themselves, and
  are not changed by this (#1972).
