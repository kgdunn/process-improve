- **Every plot of factors takes `factor_labels`.** The interaction, 3D surface, prediction-variance, desirability,
  overlay, square, perturbation, ridge-trace and steepest-ascent plots drew the factors' short names whatever labels
  were given, where the main-effects, contour, cube and profiler plots drew the labels. The interaction plot also leaves
  out a run without a result, whose setting was a line of its own with no value. The titles of the cube and square
  plots still name the factors by their short names (#1982).
