- **`plot_all_batches_per_tag` and `plot_multitags` refuse a `time_column` that a batch does not have.** A misspelled
  name drew the batch against its sample numbers, without a message: 0 to 4 where the times were 0 to 40. The error
  names the column and the batch (#1984).
