- **A best setting beyond the runs is said to be.** For a two-factor central composite design, whose runs are all
  within 1.41 of the center, the advised `search_bounds=(-1.41, 1.41)` let `optimize_responses` report the corner
  (1.41, 1.41), 1.99 from the center, and a stationary point at 1.86 as `inside_design_space`, with no hint that no run
  is near. There the variance of the predicted mean is 3.5 times the largest at any run. Best settings, alternatives,
  stationary points and points of a front now have `beyond_runs`, with the reason, the model's `leverage` where the
  fit gives it, and the `distance_from_center`. The advised box is as it was (#1980).
