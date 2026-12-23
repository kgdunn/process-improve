- **A square written `A**2` in a model formula is refused, where it was dropped without notice.** In the formula
  language a term crossed with itself is the term, so `y ~ A + B + A**2` fitted `y ~ A + B`, and `A:A` and `A*A` did
  the same. Every function and tool that takes a formula (`lm`, `analyze_experiment`, `fit_linear_model`,
  `evaluate_design`, `augment_design`, `group_test`, `tukey_nonadditivity`, `fit_across_blocks`, `ASCA` and others)
  now says to write `I(A ** 2)`; `fit_linear_model`, which takes no `I(...)`, says to put the square in a column.
  `(A + B)**2` keeps its meaning: the factors and their interaction. `^` is refused too: `A^2` fitted Python's
  bitwise exclusive or of the integers, not a square. A named model of one factor reports its formula as
  `y ~ A + I(A ** 2)`, not `y ~ (A) ** 2 + I(A ** 2)`; the fit is the same.
