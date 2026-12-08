- `covering_array` takes `existing_runs`: runs already made, which the array keeps first and adds to
  for the combinations they do not hold (#1553).
- Two agent tools: `covering_array` builds a covering array of strength 1 to 3, and
  `combination_coverage` gives the fraction of combinations a set of runs holds and, with `passed`,
  the combinations found only in failing runs (#1553).
