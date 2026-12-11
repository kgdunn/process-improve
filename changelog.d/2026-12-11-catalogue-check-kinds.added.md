- **More of the reference catalog's numbers are checked (#791).** A `library_value` check can call
  `mixture_candidates` and `from_pseudocomponents`, so the vertices and centroids of Box and Draper's
  constrained mixture regions are built by the library; a `steepest_path` check takes
  `"goal": "minimize"` for a path of steepest descent; and a `residual` check takes `"plus_mean"`, for a
  source that prints each residual with the mean added back. With them, 103 numbers that were recorded
  as `check_gap` are recomputed: the NIST handbook's factor counts, the corrected times of Anderson and
  Whitcomb's dice study, Box and Draper's mixture regions, and steps and stationary points of the course
  quizzes. 95 agree; 8 differ for a recorded cause (rounding in the source, or a quiz option its answer
  key marks incorrect).
