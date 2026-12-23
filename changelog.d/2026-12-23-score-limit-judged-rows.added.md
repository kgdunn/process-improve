- **`score_limit(judged_rows="fitted")` and `score_limit(judged_rows="new")`.** The default limit, a
  Student-t quantile times the standard deviation of the score, is close to right for new rows and
  too wide for the rows the model was fitted to: with 10 rows it is 2.26 standard deviations, where
  the 95% limit of a fitted row is 1.80, so 0.5% of the fitted rows lay beyond it and not 5%. The two new
  limits are the Hotelling's T² limits of one component. The default gives the same limit as before, and
  its docstring no longer says that it follows from an `F(1, N - 1)` law of the scores (#1971).
