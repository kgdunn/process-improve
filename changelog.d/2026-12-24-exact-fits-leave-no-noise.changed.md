- **Results the model fits exactly are given no standard error, interval or test, in the browser app.** For results
  worked out from a formula, or all the same, Learn made them from rounding: y = 60 + 4 T - 3 P on a 2^3 gave a
  standard error of 9e-15 and p-values from 0.72 to 1 for terms that are zero. It now leaves them out, and says that
  these runs leave no noise to judge by. Results all alike no longer read "The model explains 0% of the variation",
  and no longer stop the comparison of two levels with "float division by zero". A real error is judged as before,
  in any units.
