- `steepest_path(..., constraints=[...])` takes an equality, such as `"X1 + X2 + X3 == 1"` for the
  proportions of a mixture: the path starts on its plane and stays on it, following the gradient less
  its part across the plane. New `locate_on_path(path, run)` finds a run's nearest point on a path:
  its distance from the path in coded units, the leg and multiple there, and the step it falls at
  ([#798](https://github.com/kgdunn/process-improve/issues/798)).
