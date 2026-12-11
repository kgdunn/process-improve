- **A mixture screening design for a region that upper bounds or constraints cut.**
  `generate_design(design_type="mixture_screening")` refused such a region. It now gives Snee and
  Marquardt's (1976) design for it: vertices of the region, chosen for the linear Scheffé model with
  no vertex twice, and the centroid of the chosen vertices. The design has `q + 10` runs for `q`
  components, or `budget` runs, and its metadata gives `n_vertices`, `max_prediction_variance` and
  `g_efficiency`. A region in pieces (a `min_when_used`, a limit on the number of components) is
  still refused. A region that lower bounds alone leave keeps the `3q + 1` blends, and a cut region
  that is a simplex itself (upper bounds can leave an inverted one) takes them in its own coordinates
  (#1563).
