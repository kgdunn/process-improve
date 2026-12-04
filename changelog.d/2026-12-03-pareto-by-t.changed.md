- **A Pareto chart now draws t ratios by default** when every effect has a standard error and the analysis has
  no `"lenth_method"`. Before, it drew the size of each effect, which ranks terms with different standard errors
  (the squares and the main effects of a composite design) in another order. `rank_by="effect"` draws the
  effects as before (#1580).
