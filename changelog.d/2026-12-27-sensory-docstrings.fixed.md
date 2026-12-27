- **Texts of the sensory pipeline that did not match the code.** `find_predictive_descriptors` called `alpha` a
  false-discovery rate; it is the family-wise error rate within one attribute, and `random_state` seeds the permutations
  only, since the cross-validation leaves out one product at a time. `align_scores` now says that it divides a
  panelist's noise by `beta` as well, so that a panelist with `beta` 0.4 scatters 2.5 times as much. The tool
  `sensory_analyze_descriptive` says that its F-tests are of the panel before panelists are dropped or aligned, and its
  product means of the panel after that (#1983).
