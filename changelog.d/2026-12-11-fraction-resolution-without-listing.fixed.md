- `generate_design(..., design_type="fractional_factorial")` no longer runs out of memory for a fraction of many
  generators, such as 45 factors in 64 runs (2**39 defining words), with or without blocks. The resolution is
  now worked out from the design's runs by the MacWilliams identities, not by listing every defining word, so
  30 factors in 64 runs also take 0.3 s instead of 3.5 s (#1593).
- `defining_relation(design)` lists up to 20 generators (1,048,575 words, about 7 s) and refuses a longer
  relation with a `ValueError` that gives the design's resolution, where it ran out of memory before.
