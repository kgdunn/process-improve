- **`analyze_experiment(analysis_type="significance")` no longer depends on which label of a categorical factor
  sorts first.** Beside an interaction with a factor of labels, a numeric factor was tested at the first label
  alone. A factor whose slope is 0 at one label and 6 at the other was listed as not significant, beside an ANOVA
  row with a p-value of 0.0001, and as significant once the two labels swapped names. Each term is now tested on average
  over the labels, as the ANOVA and the coefficients are. It has one verdict under the name its ANOVA row has: a
  factor of three labels is `cat`, on two degrees of freedom, where the lists had `cat[T.b]` and `cat[T.c]`. A
  term that the design cannot tell apart from the others, for example an interaction aliased through a factor of
  labels, is now in `not_estimable_terms`; it had a verdict before.
