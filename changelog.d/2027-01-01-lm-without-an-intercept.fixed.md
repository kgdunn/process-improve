- **`lm` without an intercept keeps every term the runs can tell apart.** For a blend of two parts, `y ~ 0 + x1 + x2`
  dropped `x2` with no warning, as an alias of `x1`: `x2 = 1 - x1` is one only beside a constant. With a factor of two
  labels, `y ~ 0 + C(P)` lost the mean of the second. A term of such a model is now dropped when it is a multiple of
  another, or when it is one less another and the terms that stay add up to a constant. A model with an intercept is
  fitted as before (#1969).
- **The analysis of variance of a design with an empty cell.** With a factor of labels, a model such as `A*P` and a
  combination of `A` and `P` that was never run, `analysis_type="anova"` stopped with
  `IndexError: index 6 is out of bounds for axis 0 with size 6`. The interaction is now tested on the degrees of freedom
  that are left, and `anova_note` says so (#1969).
