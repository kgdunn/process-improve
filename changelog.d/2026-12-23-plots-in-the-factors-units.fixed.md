- **The plots of a fitted model read a fit, and the runs, in the factors' own units.** With
  `analyze_experiment(..., coding="actual")` every plot over the factors' coded range evaluated coefficients per
  degree at settings from -1 to +1: a factor that ran from 150 to 200 degrees was drawn from -1 to 1 degree. The
  settings are now put in the fit's units through its `factor_coding`, so a fit in either units gives one figure.
  Two still refuse a fit in actual units: the `profiler` plot, and the `overlays` of the contour plot. The coded
  range is the one that `factor_coding` gives, so for runs in coded units that stop short of -1 and +1, analyzed with
  `coding="actual"`, the axes now run over the runs' own range, as they did with the default coding.
  Likewise, the analyzed runs passed as `design_data` beside a coded fit stretched the contour to 200 coded units;
  they are now coded by the same ranges, or by those of the `region`. Runs beyond 3 coded units of a factor whose
  range neither gives raise a `UserWarning`. These plots refuse a linear blend model
  (`scheffe_linear`), as they did the models with cross-products.
