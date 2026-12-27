- **A randomization test takes little memory.** `randomization_test` and `randomization_interval` held every arrangement
  in one table: 3.2 GB for two groups of 50 values at the default 2,000,000 arrangements. They now work through the
  arrangements in blocks, in 64 MB and 98 MB, and give the same numbers for the same seed (#1972).
