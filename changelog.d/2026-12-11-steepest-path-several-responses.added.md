- **A path of steepest ascent for several responses.** `steepest_path` takes a dict of fitted models by response
  name, with a goal for each and optional `weights`, and steps along a compromise of their paths: each response
  pulls along its own steepest path, a vector of length 1 in coded units times its weight, and the path follows
  the sum. Each step holds every response's prediction, and `responses` says how fast the first leg improves
  each response as a fraction of its own steepest path's rate, which is negative for a response the path makes
  worse. Limits, a lead factor, `next_design` and `locate_on_path` work as for one response, and the
  `steepest_ascent_path` plot draws a predicted line for each response. (#798)
