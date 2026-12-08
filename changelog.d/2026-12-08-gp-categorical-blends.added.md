- `fit_gaussian_process` takes categorical inputs: a column of text or of pandas' `category` type. Two runs that
  differ in its level only are correlated by `exp(-theta)`, whichever the two levels are, and `sensitivity`
  averages its levels, each with the same weight. `suggest_next_runs` takes categorical factors and the components
  of a blend: it draws the levels from the region, keeps the limits a level carries while it searches near the
  best setting, and keeps a blend's proportions summing to 1. A blend whose components can be left out is still
  refused, as the region cannot sample it (#1374).
