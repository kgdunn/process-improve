- **`interaction_components` refuses runs that are not balanced.** Its sums of squares are those of three group
  totals, which are a component's own only in a full factorial, each run made equally often, or in a regular fraction of
  one. In a 3^2 with one run lost, a response that `A` alone sets gave `B` and both components of the interaction 37.5
  each, where they are 0, with no warning. It now raises `ValueError`: with a run lost, use the ANOVA of
  `analyze_experiment`. In a fraction, the defining component, which is the same in every run, has `df` 0 and no sum of
  squares, where it had 2 and 0.
