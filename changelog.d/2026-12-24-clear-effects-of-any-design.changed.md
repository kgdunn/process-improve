- **`evaluate_design`'s `clear_effects` is right for a design that is not a regular fraction.** It called every main
  effect and all 55 two-factor interactions of a 12-run Plackett-Burman design clear, and `confounding` said "No
  confounding detected.", because only columns correlated above 0.995 counted as aliased. An effect is now clear when
  its column is not a linear combination of the other main effects' and two-factor interactions' (a multiple correlation
  with them above 0.995, a variance inflation above 100, counts as one): none in that Plackett-Burman design, the main
  effects alone in a definitive screening design of four factors or more, every effect in a full factorial with one run
  lost, and never more effects than runs less one. The components of a mixture, which add up to 1, are not clear either.
  Regular fractions in coded units answer as before.
- **`alias_structure`, `confounding` and `clear_effects` do not depend on the units of the settings.** Each numeric
  factor is first coded about its center, the setting about which the most runs have a mirrored setting. A half fraction
  of resolution IV given with settings of 0 and 1, or 150 and 170, now has the aliases it has with -1 and +1; those
  between interactions were missed. They still list full aliases only; where effects are partly aliased,
  `result["notes"]` now counts the pairs, gives the largest correlation and names the metrics to read them in.
