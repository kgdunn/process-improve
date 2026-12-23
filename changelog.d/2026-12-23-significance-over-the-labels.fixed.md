- **`analyze_experiment(analysis_type="significance")` no longer depends on which label of a categorical factor
  sorts first.** Beside an interaction with a factor of labels, a numeric factor was tested at the first label
  alone. A factor whose slope is 0 at one label and 6 at the other was listed as not significant, beside an ANOVA
  row with a p-value of 0.0001, and as significant once the two labels swapped names. Each term is now tested on
  average over the labels, adjusted for every other term (Type III), as the t-tests of the coded coefficients are.
  The ANOVA is Type II: a main effect there is not adjusted for its own interactions. The two agree in a balanced
  design, and can differ when the runs are not balanced.
- **The significance lists have one entry for each term, under the name of its ANOVA row.** A factor of three
  labels is `cat`, on two degrees of freedom, where the lists had `cat[T.b]` and `cat[T.c]`.
- **Where the runs cannot tell some terms apart, the significance lists say which.** Aliased terms had a verdict
  each, on an arbitrary split of their joint effect. All terms are now tested in one model of full rank: main
  effects first, then interactions, each on what the terms before it leave. An interaction that nothing is left of is
  in `not_estimable_terms`, and `significance_note` names it beside each term it is aliased with. In nine runs of
  three factors at three labels, `A` keeps its verdict, and the note says that it cannot be told from `B:C`. This
  changes numeric designs with partial aliasing too: of a 12-run Plackett-Burman design in duplicate with
  interactions, where only A, B and A:B act, a factor E without effect was in `significant_terms` for 60 of 60
  simulated responses, and is now in it for none. A regular fraction, whose terms are aliased whole, has the tests it had.
