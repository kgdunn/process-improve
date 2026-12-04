- **The overlay plot and the desirability contour plot of `visualize_doe` drew an optimizer's result wrongly, or not
  at all.**
  - **A response with one limit** (at least a value, or at most a value) had no boundary drawn on the overlay plot
    and took no part in its sweet spot. It is now bounded on the side of its limit.
  - **A response to maximize** was held below its `high` on the overlay plot, and one to minimize above its `low`.
    Those are the ends of the desirability's ramp, not limits: past them the response is only better. The limits
    now follow the goal: `"maximize"` is bounded by `low` alone, `"minimize"` by `high` alone, `"target"` and
    `"in_range"` by both. The sweet spot is where the composite desirability is above zero.
  - **The edge of the sweet spot** was a staircase of grid cells. It is now the responses' own limit contours.
  - **In Plotly, each response's contours** took their colors from a color scale by level, and had no legend entry.
    They are now in the response's own color, named in the legend.
  - **`desirability_contour`** answered "no optimization data" to the output of `optimize_responses`. It now reads
    it, as the overlay plot does.
- **The cube plot** of raw data labeled every corner without a run "nan", and drew no run of a design without
  corner runs (a Box-Behnken design). It now draws each setting that was run, with the mean of its responses. The
  cube is first seen from where its eight corners are apart: from Plotly's own viewpoint the nearest and the
  farthest corner, and their two values, were on top of each other. Its axes now take `factor_labels`, which they
  ignored.
