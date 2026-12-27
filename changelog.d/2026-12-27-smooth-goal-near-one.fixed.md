- **A smooth goal that can be met almost fully is solved to the end.** `optimize_responses` stopped short where the
  composite desirability comes near 1, since its curve is flat there. To minimize y = 9.576 + 1.571 A - 1.073 B +
  0.419 C + 0.246 D with `{"goal": "minimize", "low": 8.5, "high": 11.2, "shape": "smooth"}` it reported C = -0.70
  and y = 6.39, not proven; it now reports C = -1 and y = 6.27, the lowest there is, and proven. Goals to maximize and
  minimize that are all of smooth shape are now searched on a scale that keeps its slope (#1980).
