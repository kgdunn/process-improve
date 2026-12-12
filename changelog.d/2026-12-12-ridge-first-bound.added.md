- `optimize_responses(method="ridge_analysis")` reports `first_bound`: where the ridge first meets a bound of
  `search_bounds`, with the factor, the bound, and the restriction that holds the factor there, such as
  `"x3 == 0.08"`, ready to add to `restrictions` for the next stage of the analysis (Box and Draper 2007, Section
  19.5). The ridge is followed past its largest radius, out to the box's farthest corner, so a bound is found even
  when the path ends inside the box; the point reported lies on the bound, so the next stage starts there. Path A
  of the solubility example meets x3 = 0.08 at a predicted 8.101, as Table 19.2 prints. The agent tool
  `optimize_responses` takes the `focus` of the next stage.
