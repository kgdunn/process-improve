- `nonlinear_design` and `fit_nonlinear` take categorical factors beside continuous ones (#1555). In a model
  written as text, `catalyst == 'A'` is 1 at that level and 0 at the others, so each level can have parameters
  of its own; a callable model gets the levels by name. The search tries each level of a categorical factor and
  never a setting between two, `design` and `support_points` give the levels by name, and `fixed_runs` and the
  runs of a fit give them the same way. The `nonlinear_design` agent tool takes them too.
