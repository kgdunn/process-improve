- **`evaluate_design` counts the blocks in `clear_effects`, `alias_structure` and `confounding`.** In a
  two-level design run in fixed blocks, a main effect or two-factor interaction confounded with the blocks was
  listed as clear, although `generate_design` warned of it: the half fraction of five factors in two blocks
  (`E = ABCD`, blocks on `ABC`) reported ten clear interactions, `D:E` among them, while `DE = ABC` is the
  difference between its blocks. Such an effect is now left out of the clear effects and listed under
  `confounded_with_blocks`, and its alias chain ends with `Block` (`DE = ABC + Block`). The result is the
  same whether or not the model names `Block`, which is no longer read as a factor of the generators' words,
  and for a design given as runs, with or without center runs. Two-level factors given as labels are judged
  as numeric ones are, and a factor of three or more levels is listed when any part of its effect is
  confounded, in every coding. Blocks named in `random_effects` confound nothing.
