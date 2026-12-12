- `nonlinear_design`: `d_efficiency_lower_bound` is also taken from fractions spread over the runs' settings, the
  corners of the region (up to ten factors) and a random sample of it, moved towards the best ones. A wide prior can
  need more settings than the runs have, and the bound from the runs' own settings could then read far below the
  efficiency: for eight runs of a logistic model in four factors it read 0.37 against an efficiency of 0.90, and now
  reads 0.90. It can still be below the efficiency where the best settings are neither corners nor near the sample.
  The bound can only rise.
