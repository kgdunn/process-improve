- **A run left out of a fit is named.** `analyze_experiment` and `lm` left out each run where a term has no value, as
  `np.log(A - 1.5)` at `A = 1`, and the tool said nothing: nine runs were fitted as six with an R-squared of 1.0. A
  warning now names the term and the runs, and reaches a tool's caller in `library_warnings`. A model whose terms
  have no value at any run is refused by name, where the error was "zero-size array to reduction operation maximum".
  `lm`, `fit_linear_model` and `tukey_nonadditivity` also say how many runs they left out for a missing value.
