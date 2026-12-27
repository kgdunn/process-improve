- **`error_transmission` for an input known to many digits.** The step that gives each slope was 1e-4 of the input's
  standard deviation, which is lost in the rounding of a mean much larger than it: for `a * b` with `a` = 1e6 and a
  standard deviation of 1e-6 the slope was 4.66 where it is 3. The step is now also at least 2.2e-11 of the mean. A
  standard deviation above 2.2e-7 of its mean gives the same numbers as before (#1972).
