- `recommend_strategy` screens mixture components with Snee and Marquardt's mixture screening design
  (`design_type="mixture_screening"`, `3q + 1` blends) when they span the simplex, or the smaller simplex that
  lower bounds leave. It gives each component's effect over its whole range with a standard error. In a region
  that upper bounds or constraints cut, and when the budget is too tight for `3q + 1` blends, the stage is the
  D-optimal mixture design it was before (#1563).
