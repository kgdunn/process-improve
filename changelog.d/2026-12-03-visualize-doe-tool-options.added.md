- **The `visualize_doe` tool takes the options that only `visualize_doe()` took**, so an agent, the MCP server and
  the skill can draw what a script could (#1618):
  - `region`: `contour` and `prediction_variance` shade the settings that cannot be run, `surface_3d` leaves them
    out, and `ternary` draws the triangle from the components' lower bounds and marks the blends that cannot be
    run. A region is checked whichever plot is asked for.
  - `factor_labels`: a title for each factor on the axes, in the legends and in the tooltips.
  - `model`: the model that `fds_plot`, `power_curve` and `prediction_variance` are computed for.
  - `extent`, and the contour plot's `units` and `overlays`.

  A test now fails when a plot gains an option that the tool does not take.
