- `space_filling_design` with `"maximin"`, `"audze_eglais"`, `"maximum_entropy"` and `"maxpro"` now follows its
  exchanges with a continuous search in a constrained region, a mixture and beside a `min_when_used` gap, as it
  did on the plain box: the runs move off the sample's points and spread further (for example, a larger
  smallest distance between ten blends of three components: 0.47 against 0.38). In a constrained or mixture
  region the search is made once, on the best runs the exchanges found, and for designs of up to 200
  coordinates (runs times factors); a larger design, and one in a region with a count rule, keeps the sample's
  points. `augment_design`'s `"add_runs_space_filling"` searches the same way with `"maximin"` and `"maxpro"`.
  Designs in these regions change for the same seed.
