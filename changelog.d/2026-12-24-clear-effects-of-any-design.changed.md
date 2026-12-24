- **`evaluate_design`'s `clear_effects` is right for a design that is not a regular fraction.** It called every main
  effect and all 55 two-factor interactions of a 12-run Plackett-Burman design clear, and `confounding` said "No
  confounding detected.", because only columns correlated above 0.995 counted as aliased. An effect is now clear when
  the model of every main effect and two-factor interaction determines it: none in that Plackett-Burman design, the
  main effects alone in a definitive screening design of four factors or more, every effect in a full factorial with
  one run lost, and never more effects than runs less one. The components of a mixture, which add up to 1, are not clear
  either. Regular fractions answer as before. `alias_structure` and `confounding` still list full aliases only; where
  effects are partly aliased, `result["notes"]` now counts the pairs, gives the largest correlation and names the
  metrics to read them in.
