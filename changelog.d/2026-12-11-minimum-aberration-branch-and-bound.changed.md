- The minimum-aberration search for a regular fraction (`minimum_aberration_generators`, and the blocked
  search behind `generate_design(..., n_blocks=...)`) is now a branch and bound: it bounds the word-length
  pattern of every completion of a partial set, and it skips a set that a relabeling of the base factors
  maps to one already seen. It returns the same generators as the exhaustive search it replaces, and it
  now finds designs the old search refused for having more than 500,000 generator sets, such as 13 or 16
  factors in 64 runs and 32 blocks, and 12 factors in 128 runs and 64 blocks (#1593).
- A request past what the search can rule out within its work limit (about 2.5 s) is still refused, with
  a `SearchLimitError` that says how many generator sets were left. The refusal is cached, but the first
  one in a process now costs that 2.5 s instead of an instant answer; `trade_off_table` pays it for each
  cell it cannot fill, the first time.
