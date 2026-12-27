- **`Sn` takes a long record.** It built the table of every pair of values, 1 GB for 8,000 values and 20 GB for 50,000,
  so `summary_stats` and `calculate_cpk` ran out of memory on ordinary plant data. It now takes memory in proportion to
  the number of values, 1 MB for 8,000, and gives the same number (#1972).
