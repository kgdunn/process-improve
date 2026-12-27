- **The `Normalized distance` of `batch_dtw` is the mean distance per step of the warping path.** It was divided by
  the sum of the two lengths, which is not the number of steps, so the same misfit at every sample gave 0.0050 for a
  batch as long as the reference and 0.0080 for one four times as long; both give 0.0100 now. On the bundled dryer
  data (five tags, batch 2 as the reference, `robust=False`) the worst batch goes from 0.071 to 0.103. With
  `batch_weighting="huber"`, which reads this number, the weights of the tags move by up to 0.02 there (#1984).
