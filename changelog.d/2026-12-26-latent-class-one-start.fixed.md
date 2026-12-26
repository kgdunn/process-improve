- **`choice_latent_class` warns when only one of its ten random starts reached its fit.** The likelihood of a latent
  class model can have several maxima, and a fit with too many classes changed with `random_state` with no word: one
  study fitted with four classes gave three different solutions for three seeds. When `starts_at_best` is 1, a
  `RuntimeWarning` now says that another start may find a larger likelihood, with other classes, and what to do. The
  fits do not change (#1991).
