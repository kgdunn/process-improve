- `evaluate_design` gives the `alias_structure`, `clear_effects` and `minimum_aberration` of a two-level
  fraction past 24 generators, which it refused before because the defining relation is too large to list.
  45 factors in 64 runs (2^39 - 1 words) take under a second. Each effect is reduced against the generators
  to a coset, and effects in the same coset are aliased; the word-length pattern is counted from the
  design's columns by the MacWilliams identities, the count `resolution` already used. Past 24 generators
  `max_alias_order` above 3 is refused, as its chains would list as many effects as the words (#1593).
