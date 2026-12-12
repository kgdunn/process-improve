- A blend written with five decimals or fewer meets a limit, and sums to 1, to its rounding in
  `DesignRegion.feasible` and in `orthogonal_mixture_blocks`, as a candidate blend or a run already made
  does in a constrained mixture design: three fats of 0.4 / 3 written as 0.13333 are inside
  `a + b + c >= 0.4`, and a common run of 0.33333 three times is the centroid (#1742). A blend written with
  more decimals is judged as before.
