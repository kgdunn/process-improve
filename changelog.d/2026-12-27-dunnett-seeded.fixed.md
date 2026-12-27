- **`dunnett_vs_control` and `compare_products` give the same Dunnett p-values in every call.** SciPy integrates them
  by a randomized rule that was not seeded, so a p-value near 0.40 read 0.40093, 0.40102 and 0.40096 in three identical
  calls. Both functions take `random_state`, 0 by default. The docstrings also say that this test keeps the variance
  between panelists in its error, and that the `Residual` row of the ANOVA is the error of the Tukey comparisons only
  with one factor and no `within` (#1983).
