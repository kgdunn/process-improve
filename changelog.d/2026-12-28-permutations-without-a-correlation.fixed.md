- **A permutation without a held-out correlation no longer lowers `r_cv_p`.** `compare_cv_criteria` left such a
  permutation out of the count of those that reach the observed correlation, but kept it in the total. It happens on
  small two-level designs: with a yes/no response over a 2x2 design in triplicate, 38 of the 199 permutations have
  no second component, whose p-value was 0.365 and is 0.451. Where every permutation has a correlation the numbers are
  as before (#1978).
