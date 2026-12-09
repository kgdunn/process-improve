- `space_filling_design` with `"maximin"`, `"audze_eglais"`, `"maximum_entropy"` and `"maxpro"` now follows its
  exchanges with a continuous search in a constrained region, a mixture and beside a `min_when_used` gap, as it
  did on the plain box: the runs move off the sample's points and spread further (for example, a larger
  smallest distance between ten blends of three components: 0.47 against 0.38). In a constrained or mixture
  region the search is made for designs of up to 400 coordinates (runs times factors). The augmenting
  `"maxpro"` search does the same. Designs in these regions change for the same seed.
