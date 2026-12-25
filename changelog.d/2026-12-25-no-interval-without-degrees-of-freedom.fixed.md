- **`PLS.prediction_interval` refuses a fit that leaves nothing to estimate the error from.** Five components of six
  rows leave no degree of freedom (rows - components - 1), and the interval came back with a width of 0, without a word:
  it covered none of 800 new rows. It now fails with the counts and what to do, for a fit that leaves less than one
  degree of freedom, a weighted fit's effective number of rows included. `predict` works as before (#1986).
