- **`dunnett_value` on 1 or 2 degrees of freedom.** The search for the value stopped at 50, so a value beyond it failed
  with "f(a) and f(b) must have different signs", as a one-sided value below 0 did. `dunnett_value(0.99, 1, 1)` now
  gives 63.66, which is Student's t, and `dunnett_value(0.3, 1, 10, alternative="greater")` gives -0.542 (#1972).
