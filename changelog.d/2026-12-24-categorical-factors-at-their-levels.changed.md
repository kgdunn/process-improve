- **`optimize_responses` puts a two-level categorical factor at one of its two levels.** It searched such a factor as
  a number from -1 to +1. For a response of about `50 + T + 8 S` with a target of 50 it reported a catalyst `S` of
  0.115, a composite desirability of 1.0 and a proven optimum; no run has that catalyst, and at its two levels the
  best is 0.30. `"desirability"` and `"pareto_front"` now search each combination of levels, up to 64, and name the
  labels under the new key `levels`; more are searched only by `"desirability"`, where every model is first-order.
  `"stationary_point"`, `"canonical_analysis"`, `"ridge_analysis"` and the steepest paths, `steepest_path` among them,
  refuse such a factor, as each moves it through settings that do not exist. A ridge and a canonical analysis take one
  held at a level with `restrictions=["S == 1"]`. The `ridge_trace` plot, which drew a catalyst at 0.47, refuses one
  among the factors it plots (#1980).
