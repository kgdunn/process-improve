- **`visualize_doe(plot_type="design_points")`: a design's runs over each pair of its factors**, one panel a
  pair, in Plotly and in ECharts, and through the `visualize_doe` tool.
  - A marker is a place that was run, with the number of runs there when it is more than one.
  - The runs are grouped by marker and by color: by `color_by` (a column of the design), or else as the original
    and the added runs when `analysis_results` is the output of `augment_design`, or else by the design's `Block`
    column. Two groups with runs at one place are drawn side by side.
  - The chart's metadata holds, for each pair, the number of places that were run and the fewest and the most
    runs at one place.

  The user guide's page on evaluating a design works an example. Closes #1581.
