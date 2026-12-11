- `generate_design(..., design_type="fractional_factorial")` no longer runs out of memory for a fraction of many
  generators, such as 45 factors in 64 runs (2**39 defining words), with or without blocks. The resolution is
  now worked out from the design's runs by the MacWilliams identities, not by listing every defining word, so
  30 factors in 64 runs also take 0.3 s instead of 3.5 s (#1593).
- `defining_relation(design)`, and `evaluate_design`'s `defining_relation` and `alias_structure` metrics and
  `augment_design`'s foldover, which list every word, now refuse a relation of more than 24 generators
  (16,777,215 words) with a `ValueError`, where they ran out of memory before: the list doubles with each
  generator, and 25 would take about 14 GB. `defining_relation` gives the design's resolution in its message.
