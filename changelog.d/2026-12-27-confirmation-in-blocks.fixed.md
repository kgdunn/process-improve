- **Confirmation runs of a blocked study are judged with the variation between the blocks.** Runs that name no block are
  made in a block of their own, which shifts them, and `analyze_experiment(analysis_type="confirmation_test")` left that
  shift out of the interval: with blocks that differ by twice the noise of a run, a correct model failed to confirm in
  half of the cases at a stated 5%. The interval now holds it, from the spread of the study's own blocks, and a correct
  model fails in at most 5% where the blocks are balanced over the factors. With two blocks, or where the blocks change
  the factors' effects, that spread is not known: `confirmed` is None and a `note` says why. Runs made in a block of the
  study are judged as before when their `Block` column names it. A prediction for the average block has a
  `prediction_note` on what its interval leaves out.
