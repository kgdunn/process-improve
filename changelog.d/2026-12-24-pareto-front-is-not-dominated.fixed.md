- **No setting of the region beats a point that `optimize_responses(method="pareto_front")` reports.** Where a response
  lacks a factor that another has, as after a model is reduced, an end of the front could be beaten: for a yield of
  `50 + 5A` and a purity of `80 - 4A + 3B - 3B^2` it reported A = 1, B = 0, with a purity of 76.00, where B = 0.5 has
  the same yield and 76.75. The `nadir` of the purity was 70.0, and is 76.75, the worst on the front. The points in
  between move where the nadir did, as it sets their spacing. Points inside the front that a search had left short
  of it are now on it, and the front no longer changes with a response in very large or very small units, apart
  from ties between settings that are as good. For three responses or more the `nadir` is an estimate, and the
  documentation now says so (#1980).
