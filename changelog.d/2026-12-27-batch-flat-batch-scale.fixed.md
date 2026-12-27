- **`determine_scaling` leaves a batch in which a tag is flat out of that tag's range.** Such a batch was counted with
  a range of 1.0, in whatever units the tag has: with `robust=False`, one flat batch in ten moved a range of 0.010 to
  0.109 (the default, a robust average, gave 0.0096 before and after). `BatchScaler`, `batch_dtw` and `DTWAligner` use
  this range. On the bundled dryer data the range of `DifferentialPressure`, flat in 16 of 71 batches, is 0.611 where
  it was 0.662, and 4.686 where it was 3.855 with `robust=False` (#1984).
