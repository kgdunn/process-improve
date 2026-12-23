- **With a factor of labels, the lists of `analyze_experiment(analysis_type="significance")` hold terms, not
  contrasts.** `S` stands where `S[T.Wet]` stood, and a factor of three labels is one entry on two degrees of freedom.
  Terms that the runs cannot tell apart are one entry, their alias chain, as with numeric factors: `A:B + C:D`. A term
  that the others reproduce, by no single chain, moves to `not_estimable_terms`; each had a verdict before, on an
  arbitrary split of the joint effect. In nine runs of three factors at three labels fitted with interactions that is
  every term, and `significance_note` says to fit a smaller model. A term reproduced in part, such as a factor of four
  labels made in two blocks, is tested on the rest, and the new `partially_tested_terms` gives its `df_tested` and
  its `df_term`, here 2 and 3. In a `scheffe_quadratic` model the process factor and its interactions with the
  components reproduce one another, so they are not estimable there; `scheffe_linear` tests the factor.
