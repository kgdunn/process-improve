- **The ridge trace reads `hold_values`, and traces a first-order model.** `visualize_doe(plot_type="ridge_trace")`
  drew the ridge over two of three factors with the third at its center, whatever `hold_values` gave it: with
  C at +1 the trace began at 50 where the model gives 53. A model without second-order terms was drawn as a flat
  line: the maximum of `10 + 3A + 4B` at radius 1.5 is 17.5, along the path of steepest ascent, and not 10. The
  title now says that the ridge is that of the maximum response. A model with a term beyond second order, which
  the plot left out, is refused with the term's name.
