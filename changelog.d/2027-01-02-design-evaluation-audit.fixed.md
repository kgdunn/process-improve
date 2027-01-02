- **The bands of a predicted curve rest on the whole plots when the design has them.** `FunctionalFit.predict` widened
  them by the residual degrees of freedom of the runs, so 95% bands covered the true curve 84% of the time with 6 whole
  plots; they now cover it 91% of the time. The residuals of a whole plot are scaled together. The simultaneous
  band, in every design, takes its multiple from the largest of the t statistics along the curve, and not from that of the
  bootstrap's draws, which are few for a few whole plots: bands of the same seed change a little (#1979).
- **`analyze_functional_experiment` no longer warns a caller with a `WholePlot` column about an `analysis_type`** that
  it does not have (#1979).
- **The largest prediction variance over the cube is higher where it lies on an edge or a face.** `g_efficiency`, `fds`
  and the criteria of a design looked at the sample and the corners, and reported a five-factor face-centred composite
  design 3.6% low. They now look at the middles of the edges and faces too, with up to 8 factors, so some G-efficiencies
  are a little lower (#1979).
- **The D-efficiency of an ill-conditioned design no longer comes out as `None`** because rounding turned the sign of a
  determinant (#1979).
- **A D-, A- or E-efficiency has a note where 100 is not the best there can be:** for a mixture model in proportions, and
  for runs outside -1 to +1. A good mixture design scored 4 with no word about the scale (#1979).
- **The powers of `evaluate_design` say which test a whole term has with `sigma_known`.** The new key
  `effect_power_sigma_known` is always `False`: that F test takes its error from the residual (#1979).
- **`worst_d_ratio` of `run_loss` is called a ratio of D-criteria**, which are not divided by the number of runs. It was
  called a D-efficiency, and differs from the ratio of two `d_efficiency` values by N / (N - 1). The design catalog's page
  says so too (#1979).
