- **The tool `extract_batch_features` takes `last` in time order when `time_column` is given.** It took the last row
  listed, while `area` in the same call sorted by time: 2.0 where the value at the latest time was 4.0 (#1984).
