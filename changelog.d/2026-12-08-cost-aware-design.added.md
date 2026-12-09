- `cost_aware_design(factors, change_cost, budget, run_cost=...)` chooses a design and its run order together
  within a budget for runs and for changes of costly factors (#1372). Each costly factor has its own stretches of
  unchanged runs, which share an error, so the stretches of two factors may cross (a staggered-level design); the
  design is the one of most information under those errors that the search finds, over a few numbers of runs or
  the one given. A budget below the cheapest design that estimates the model is refused with that cost. With one
  costly factor the design is a split-plot design; with none, `generate_design`'s D-optimal design in the
  trend-robust order. The result carries a `<factor>_stretch` column for each costly factor, the strata to analyse
  it with.
