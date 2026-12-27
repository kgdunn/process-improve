- **A goal with limits far beyond the responses is solved to the end.** The composite desirability is then nearly level
  over the whole region, and `optimize_responses` stopped anywhere on it. To maximize y = 10 - 1.251 A + 0.589 B -
  0.841 C - 0.506 D between `low=-950` and `high=970` it reported (-0.81, 0.95, 0.52, 0.57), with y = 10.8; the best
  corner, (-1, 1, -1, -1) with y = 13.2, is now reported and proven. A search that stops short by less than 1% of
  what the desirability varies over its starts gives the setting it gave, not proven, as before (#1980).
