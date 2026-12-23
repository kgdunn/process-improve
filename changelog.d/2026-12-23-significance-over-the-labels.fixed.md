- **`analyze_experiment(analysis_type="significance")` no longer depends on which label of a categorical factor
  sorts first.** Beside an interaction with a factor of labels, a numeric factor was tested at the first label
  alone. A factor whose slope is 0 at one label and 6 at the other was listed as not significant, beside an ANOVA
  row with a p-value of 0.0001, and as significant once the two labels swapped names. Each term is now tested on
  average over the labels, adjusted for every other term (Type III), as the t-tests of the coded coefficients are.
  The ANOVA is Type II: a main effect there is not adjusted for its own interactions. The two agree in a balanced
  design, and can differ when the runs are not balanced.
- **The significance lists have one entry for each term, under the name of its ANOVA row.** A factor of three
  labels is `cat`, on two degrees of freedom, where the lists had `cat[T.b]` and `cat[T.c]`. Where factors of
  labels are aliased, for example nine runs of three factors at three labels, an interaction that cannot be told
  from the other terms is in `not_estimable_terms`; it had a verdict before, on an arbitrary split of the joint
  effect. A main effect aliased with interactions keeps a verdict, which takes those interactions as absent, and
  `significance_note` names it.
