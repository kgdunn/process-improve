- **`allocate_runs` refuses a number that is not finite, by name, and a budget that is too large.** A
  NaN ended in `StopIteration` and an infinite budget in `OverflowError`, and a large budget ran
  without limit: it now tabulates at most 1,000,000 splits, and the message says so.
