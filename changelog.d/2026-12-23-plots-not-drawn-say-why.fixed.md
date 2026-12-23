- **A plot that cannot be drawn says why in Plotly too.** `visualize_doe` returned a blank Plotly figure, without a
  title, for every plot it does not draw, such as a Box-Cox plot of a response with a value of 0. Both the Plotly figure
  and the ECharts option now have the title and, where there is more to say, the reason below it in lines that fit. The
  reason is in `data["metadata"]["reason"]`.
