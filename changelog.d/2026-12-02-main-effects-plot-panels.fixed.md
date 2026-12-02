- **The main-effects plot has a panel for each factor.** Every factor shared one numeric axis, so with
  factors in their own units one at 195 to 205 squeezed the others against zero, and a factor given as labels
  lost its line. Each factor now has its own panel and axis (a category axis for labels), and the panels share
  one response axis with round ends, so the slopes can be compared. The runs are drawn as points behind the
  line that joins the level means, which now carries a marker at each mean. Where the level means of a
  factor also differ by the other factors' squares, as in a definitive screening design, a composite design
  or a two-level design with center runs, the line is dashed and the title says that its bend is not that
  factor's curvature alone; `metadata["notes"]` names the factors. A full three-level factorial keeps its
  solid lines. Both chart adapters now give a line or scatter panel a category axis when its scale is one,
  and the response range its layers ask for; the ECharts adapter names each panel's axis under its middle.
