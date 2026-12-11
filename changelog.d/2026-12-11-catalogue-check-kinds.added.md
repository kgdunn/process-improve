- **More of the reference catalog's numbers are checked (#791).** A `library_value` check can call
  `mixture_candidates` and `from_pseudocomponents`, so the vertices and centroids of Box and Draper's
  constrained mixture regions, and the run counts of their simplex designs, are built by the library; a
  `steepest_path` check takes `"goal": "minimize"` for a path of steepest descent; and a `residual` check
  takes `"plus_mean"`, for a source that prints each residual with the mean added back. 116 numbers that
  were recorded as `check_gap` are now recomputed, by these and by check kinds the catalog already had: the
  NIST handbook's factor counts, the corrected times of Anderson and Whitcomb's dice study, Box and
  Draper's mixture designs and regions, and steps and stationary points of the course quizzes and the
  book. 107 agree; 9 differ for a recorded cause (rounding in the source, or a quiz option its answer key
  marks incorrect). 4 more are recorded as `not_a_result`: a change of variables to pseudocomponents, and a
  caption that prints no count.
