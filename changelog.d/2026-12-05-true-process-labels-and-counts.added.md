- **`TrueProcess`: factors of labels, and pass/fail and count responses.** A factor of labels is
  coded as `analyze_experiment` codes it: two labels are one column, -1 and +1 in sorted order;
  three or more are effects coded, with a term `"M[S.x]"` for each level but the last (a pandas
  Categorical sets the levels and their order). `distribution="binomial"` (with `trials`) draws
  successes with a logit link, and `distribution="poisson"` draws counts with a log link; `sigma`
  is then left unset. Before, any column of labels in the design raised
  `could not convert string to float`, even for a factor no term named.
  `simulate_design_performance` still takes a normal process in numeric factors, and says so when
  given another ([#1587](https://github.com/kgdunn/process-improve/issues/1587)).
