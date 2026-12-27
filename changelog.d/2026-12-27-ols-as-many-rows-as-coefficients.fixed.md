- **`OLS` with as many rows as coefficients says what it cannot estimate.** Such a fit passes through every row. It gave
  infinite standard errors and t-values of 0 with three warnings from NumPy; one warning now says that no row is left to
  estimate the error from, and what rests on it is NaN. `multiple_linear_regression` does the same (#1972).
