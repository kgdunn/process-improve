- **Two plots of a fitted blend**, from `visualize_doe` and its tool.
  - `plot_type="ternary"`: the fitted response of a Scheffé model over three components, as labeled contours on a
    triangle, with the runs. A `region` of the blend draws the triangle from the components' lower bounds, marks
    the blends that cannot be run in gray and draws no contour over them. Of four components or more, three are
    drawn (`factors_to_plot`, or else the three whose Cox trace moves the fitted response most) and the others are
    held (`hold_values`, or else as in the reference blend). The chart's metadata holds the contour levels, and
    the lowest and the highest fitted response on the triangle with their blends.
  - `plot_type="cox_trace"`: the fitted response along each component's Cox direction through the reference
    blend, as far as the design goes. Its metadata holds the effects that `analysis_type="effects"` reports.
  - Both read every Scheffé model, the full cubic included, and refuse a model of components beside process
    variables. The plots over a box now name these two when they refuse a blend.

  The new user-guide page "Reading a fitted blend" works an example. Closes #1576.
