- **The two correlations between second-order terms say which they are.** The max |r| of `compare_designs` is the plain
  correlation of two columns, as in the `column_correlation` of `evaluate_design`; the `correlation` metric first takes
  the main effects out of each column. On four columns of a 12-run Plackett-Burman design they are 0.33 and 0.43. No
  number changes. The reason given for the second was wrong: a mean that is not zero cannot inflate a Pearson
  correlation, and what the metric gains is that it does not depend on a shift of the coding.
