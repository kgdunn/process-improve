- **The p-values of the random terms of `mixed_assessor_model_reml` were twice too large.** A variance cannot be
  below zero, so its likelihood-ratio statistic is zero half of the time when the variance is zero, and `p_value` in
  `random_effects` now allows for it. On 2,000 simulated panels without disagreement (8 panelists, 6 products,
  2 replicates, `replication=None`), the product-by-panelist term had a p-value of 0.10 or less in 4.9%, and has it in
  9.1% now. `alpha_random` acts on these p-values, so its default of 0.1 keeps terms that it removed before, and the
  F-tests can move: on the TVbo panel with two product factors, those of 5 of the 15 attributes do. Pass
  `alpha_random=0.05` for the results of version 2.9 and of SensMixed (#1983).
