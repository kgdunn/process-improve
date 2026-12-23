- **`analyze_experiment(analysis_type="significance")` no longer depends on which label of a categorical factor
  sorts first.** Beside an interaction with a factor of labels, a numeric factor was tested at the first label
  alone. A factor whose slope is 0 at one label and 6 at the other was listed as not significant, beside an ANOVA
  row with a p-value of 0.0001, and as significant once the two labels swapped names. In a model with a factor of
  labels each term is now tested on average over the labels, on what no other term or block can reproduce (Type
  III). The ANOVA is Type II, so the two can differ when the runs are not balanced. A Scheffé model with a process
  factor of labels is tested so as well. The lists of a model of numeric factors do not change.
