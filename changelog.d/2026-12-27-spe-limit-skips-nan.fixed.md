- **`spe_calculation` gives one limit for the same numbers in an array and in a Series.** A NaN, the SPE of a row with
  nothing observed, made the limit of an array NaN, which no row is beyond: for 1, 2, NaN, 1.5, 1.2 it gave NaN, and
  2.169 for the same values in a Series. The NaN is now left out of both, and a list is taken too.
