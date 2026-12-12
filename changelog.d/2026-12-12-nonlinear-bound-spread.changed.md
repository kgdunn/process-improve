- `nonlinear_design`: `d_efficiency_lower_bound` is also taken from fractions spread over the runs' settings and a
  sample of the region, moved towards the best ones. A wide prior can need more settings than the runs have, and
  the bound from the runs' own settings could then read far below the efficiency (0.23 against 0.98 for five runs
  of a logistic model); it now comes within a percent of it in the cases checked. The bound can only rise.
