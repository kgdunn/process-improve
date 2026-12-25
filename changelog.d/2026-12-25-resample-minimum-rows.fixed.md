- **A batch too short for its interpolation is refused by name.** `resample_to_reference` and `ResampleAligner` said 2
  rows were enough, and then failed inside scipy ("The number of derivatives at boundaries does not match") for a batch
  of 2 or 3 rows, as the default cubic interpolation needs 4. The check now asks for what the chosen interpolation
  needs, names the batches that are too short, and says that `"linear"` needs 2. `batch_dtw` checks its reference batch
  in the same way, before it aligns anything, and an interpolation that does not exist is refused with the ones that do
  (#1984).
