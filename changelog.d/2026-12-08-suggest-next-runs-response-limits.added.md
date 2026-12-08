- `suggest_next_runs` takes `response_limits`: other responses to hold inside limits while one improves, as
  `{"purity": (98.0, None)}`. Each gets a Gaussian process of its own, and a run is judged by its expected
  improvement times the probability that every limited response is inside its limits. The best so far is the
  best run that meets them; while none does, the next run is where meeting them is most likely, and the best
  and the improvement ratio are NaN. The `suggest_next_runs` tool takes the same field (#1374).
