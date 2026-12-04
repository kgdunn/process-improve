- **The plots of an optimum mark the best settings, and the plots of a region mark its runs** (`visualize_doe`).
  - `overlay` and `desirability_contour` of the output of `optimize_responses` mark the best settings, with the
    response predicted for each in the tooltip. The chart's metadata holds them as `best_settings`; the
    desirability the contour plot computes there is the optimizer's.
  - `surface_3d` with `design_data` draws the runs on its slice at their measured response (on the model's scale,
    for a transformed response), so a run's height above the surface is its residual.
  - `cube_plot` with a fitted model and `design_data` marks the runs beside the predictions at the corners. The
    metadata holds `design_points`: each setting that was run, with its number of runs and their mean.
  - `visualize_doe` takes the options of one plot type: `extent`, and the contour plot's `units` and `overlays`,
    which only the plot classes took. An option the plot type does not take raises `TypeError`, by name.

  The new user-guide page "Reading an optimum" works an example. Part of #1581.
