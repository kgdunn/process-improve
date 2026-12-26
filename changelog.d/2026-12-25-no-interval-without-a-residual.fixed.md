- **`PLS.prediction_interval` refuses a fit that has no residual to estimate the error from.** Five components fit six
  centered rows exactly, and the interval came back with a width of 0, without a word: it covered none of 800 new rows.
  The call now fails, with what to do, when three things hold: no `cv_result` is given, the rows less the components
  less 1 are fewer than one, and the residuals of every response are zero to rounding error. Every other fit has the
  interval it had. `predict` works as before (#1986).
