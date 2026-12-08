- **The main-effects plot draws a panel for each factor** (#1577). Each factor has its own axis, its levels as
  categories, so a factor at 195 to 205 no longer squeezes one at -1 to 1 against zero, and a categorical
  factor's line is drawn by its levels' names; the panels share the response axis. The runs are drawn as grey
  points behind the averages; a grid of more than one row is drawn taller, a row at a time. A panel whose middle
  average holds a different amount of the other factors' squares or interactions than its end averages, as in a
  definitive screening or a central composite design, is marked with an asterisk, and the chart's title says
  that a bend there need not be the factor's own. The Plotly adapter now
  gives a category axis to a layer that asks for one (text that reads as numbers was put on a number line) and
  draws a line's points when its style asks for them, as the ECharts adapter did; the ECharts adapter names
  each category once and gives panels that share an axis one range. factori.al's chart of the average result
  at each setting has the same panels, with the asterisk on the factor's axis and its meaning in the caption.
