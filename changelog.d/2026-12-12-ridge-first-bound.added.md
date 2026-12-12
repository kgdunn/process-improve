- `optimize_responses(method="ridge_analysis")` reports `first_bound`: where the ridge first meets a bound of
  `search_bounds`, with the factor, the bound, and the restriction that holds the factor there, such as
  `"x3 == 0.08"`, ready to add to `restrictions` for the next stage of the analysis (Box and Draper 2007, Section
  19.5). Path A of the solubility example meets x3 = 0.08 at a predicted 8.101, as Table 19.2 prints.
