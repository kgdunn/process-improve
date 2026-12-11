- `generate_design(..., n_blocks=...)` now builds blocked fractions that it refused before for having more
  than 500,000 generator sets to score, such as 13 or 16 factors in 64 runs and 32 blocks, and 12 factors
  in 128 runs and 64 blocks (#1593). When the least aberrant fraction of all does not split into the
  blocks, a branch and bound over the fractions that do finds the same generators that scoring every set
  would, up to 128 runs. It bounds the word-length pattern of every completion of a partial set, and it
  skips a set that a relabeling of the base factors maps to one earlier in order.
- A blocked request that the branch and bound cannot finish within its work limit (about 2.5 s) is still
  refused with a `SearchLimitError`; the refusal is cached. Past 128 runs it is refused at once, as before.
  The unblocked search (`minimum_aberration_generators`) is unchanged.
