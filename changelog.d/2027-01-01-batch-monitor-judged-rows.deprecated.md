- **`BatchMonitor` without `spe_judged_rows` will give the SPE limits for new batches from 3.0.** Until then it gives
  those for the reference batches, as before, with a `FutureWarning`. A new batch in control exceeds these at 23% of its
  samples at a stated 5% (30 batches, two components), and the limits for new batches at 8%. Pass
  `spe_judged_rows="new"` when the model was fitted to the reference batches, or `"fitted"` when it was not; either
  silences the warning (#1971).
