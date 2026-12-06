- **Fast flexible filling: a space-filling design with categorical factors.**
  `generate_design(..., design_type="fast_flexible_filling")` cuts a uniform sample of the region into
  as many clusters as there are runs (Ward's method) and takes one sample point from each, the set
  that does best on the maximum projection criterion (Lekivetz and Jones, 2015). It is the one
  space-filling type that takes categorical factors beside continuous ones, with constraints that
  name their levels, and it places hundreds of runs in seconds, 1000 at most. `maxpro_criterion`
  takes `n_levels` and then computes the criterion for continuous and categorical factors together
  (Joseph, Gul and Ba, 2020). The `generate_design` tool takes the new type (#1562).
