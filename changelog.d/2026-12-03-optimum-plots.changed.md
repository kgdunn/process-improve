- **The overlay plot and the desirability contour plot, in `visualize_doe`.**
  - Of an optimizer's result, the factors not plotted are held at the best settings and not at the center, so the
    plot is the slice the best settings are on. `hold_values` still moves the slice.
  - The overlay's "Sweet spot" layer holds the margin (how far inside its limits the nearest response is, as a
    fraction of the response's range on the plot; zero or more in the sweet spot) and not a mask of ones. It is
    drawn as a constraint contour with the fill `SWEET_SPOT_FILL`, which replaces `SWEET_SPOT_COLORSCALE` in
    `process_improve.visualization.colors`.
  - In the overlay's metadata, `n_bounded_responses` counts a response with one limit, and `specification_limits`
    holds `None` for a side without a limit.
  - Limits with `low` not below `high` raise `ValueError`.
  - The axes of both plots reach as far as the runs in `design_data` and the best settings (and `extent`), as the
    contour plot's do.
