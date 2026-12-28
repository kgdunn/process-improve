- **A plot of a fit on a transformed response names the scale it draws.** With `transform="log"` the contour, 3D
  surface, cube, square, perturbation, ridge-trace, steepest-ascent, ternary and Cox plots, and the overlay and the
  profiler of an optimizer's result, drew log values as "Response" or under the response's own name, and the residual
  plots labeled the axis "Fitted y": a contour at 4.5 read as a response of 4.5 where it is 90. They now say `log(y)`,
  as the actual-by-predicted plot does. What is drawn did not change (#1982).
