- The ECharts figures of the designed-experiment plots now draw what the Plotly figures draw
  ([#1616](https://github.com/kgdunn/process-improve/issues/1616)):
  - A significance threshold, reference line or band beyond the data is in view: the axis is widened
    to it, at round numbers. On a Pareto chart where no effect is significant, the ME and SME lines were
    above the top of the axis.
  - An axis of points or lines is fitted to the data, not started at zero; an axis of bars still starts
    at zero.
  - The axis titles of a one-panel figure are centered beside their axes, where a long one is no longer
    cut off.
  - A figure of two or more named layers has a legend, each name in its layer's color.
  - A contour (the `contour`, `desirability_contour` and `prediction_variance` plots) is a heat map with
    a color scale, in the library's surface colors; it was one solid color. The `overlay` plot draws each
    response's limits as the cells they pass through, in the response's color, over its sweet spot. The
    runs and lines on such a plot are placed on its grid, at the nearest grid point; a point beyond the
    grid, such as a stationary point outside the region, is not drawn.
  - The 3D surface is drawn over its factors' grid, colored by its height, and the cube plot draws its
    twelve edges and writes the value at each corner.
- `Encoding.domain` fixes the range of a 2D panel's x axis and first y axis of values, in both the
  Plotly and the ECharts figure; it was ignored.
