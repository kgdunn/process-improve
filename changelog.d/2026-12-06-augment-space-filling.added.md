- **Space-filling runs added to a design.** `augment_design(design, "add_runs_space_filling",
  n_additional_runs=..., method="maximin" | "maxpro")` adds runs that fill the gaps the existing
  runs leave, with no model in mind: for example after a factorial, before a Gaussian-process
  model. The existing runs stay, and count as runs the new ones keep away from. `"maximin"` makes
  the smallest distance from a new run to any other run large; `"maxpro"` gives each new run levels
  that no other run uses, in every factor. It works in the coded box, in a `region` with limits,
  and for mixture blends in the simplex they span. `space_filling_runs` in
  `process_improve.experiments.designs_space_filling` is the function beneath it, and the
  `augment_design` tool takes the new type and `method` (#1565).
