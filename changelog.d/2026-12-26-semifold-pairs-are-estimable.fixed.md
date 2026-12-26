- **`augment_design` says which effects the combined runs now estimate together.** Effects that a semifold (or runs
  chosen for a model) leaves correlated were reported as "not estimable independently of each other". For a semifold of
  a 2^(4-1) design the 12 runs do estimate all six two-factor interactions, each with 1.5 times the variance it would
  have uncorrelated. The explanation now gives, for each pair, the model in which the runs estimate both effects (the
  one with every two-factor interaction, or the main effects and that pair) and their variance inflation, or says that
  they are not estimable together beside the main effects. With `new_runs_block=True` each model holds the shift
  between the two blocks too, and the explanation says so: a semifold of a 2^(5-2) design then cannot tell A from B:D.
