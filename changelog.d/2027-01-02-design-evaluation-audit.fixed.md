- **The bands of a predicted curve rest on the whole plots when the design has them.** `FunctionalFit.predict` widened
  them by the residual degrees of freedom of the runs, so 95% bands covered the true curve 84 to 87% of the time with 6
  whole plots; they now cover it 90 to 93% of the time. The residuals of a whole plot are scaled together. factori.al left
  the whole plots out of the analysis of curves, and now keeps them; for plot rows that cross plot columns it says that the
  bands leave them out (#1979).
- **The simultaneous band of a predicted curve is wider where the degrees of freedom are few.** Its multiple comes from the
  largest of the t statistics along the curve, each with an error of its own, and not from that of the bootstrap's draws,
  which are few for a few whole plots. It is the same for every new point. `FunctionalFit.curve_maps` returns the
  draws as `largest_departures` (#1979).
- **`analyze_functional_experiment` no longer warns a caller with a `WholePlot` column about an `analysis_type`** that
  it does not have (#1979).
- **The D-efficiency of an ill-conditioned design no longer comes out as `None`** because rounding turned the sign of a
  determinant, and the determinant of a nearly collinear model keeps its digits (#1979).
- **A D-, A- or E-efficiency of a mixture, or of runs outside -1 to +1, has a note that its 100 is no grade.** A good mixture
  design scored 4 with no word about the scale (#1979).
- **The powers of `evaluate_design` say which test a whole term has with `sigma_known`.** The new key
  `effect_power_sigma_known` is always `False`: that F test takes its error from the residual (#1979).
- **`worst_d_ratio` of `run_loss` is called a ratio of D-criteria**, which are not divided by the number of runs. It was
  called a D-efficiency, and differs from the ratio of two `d_efficiency` values by N / (N - 1). The design catalog's page
  says so too (#1979).
