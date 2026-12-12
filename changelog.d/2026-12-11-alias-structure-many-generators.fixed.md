- `evaluate_design` gives the `alias_structure`, `clear_effects`, `minimum_aberration` and `resolution` of a
  two-level fraction past 24 generators, which it refused before because the defining relation is too large
  to list. 45 factors in 64 runs (2^39 - 1 words) take under a second. Each effect is reduced against the
  generators to a coset, and effects in the same coset are aliased, so no word is listed; this is used at
  every size where the effects of up to `max_alias_order` factors are at most 2,000,000, and 20 factors in
  32 runs now take under a second where they took 103 s and 5.6 GB. Where the words outnumber the runs, the
  word-length pattern is counted from the design's columns by the MacWilliams identities. The chains are
  refused only when the effects are more than 2,000,000 and the relation has more than 2^24 - 1 words (#1593).
- A letter repeated in a generator cancels: `E=AABC` is the word `BCE`, which `evaluate_design` read as `ABCE`.
