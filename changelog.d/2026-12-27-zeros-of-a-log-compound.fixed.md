- **The docstrings of `process_improve.chemistry` say what `apply_transform` does with a zero.** It replaces every zero
  of a compound that it takes to a log, also one declared essential or left unknown in `classify_zero_states`, which it
  does not read. The module said that nothing is taken as censored unless declared. A compound whose zeros are essential
  belongs in the presence layer, not in the block to transform (#1983).
