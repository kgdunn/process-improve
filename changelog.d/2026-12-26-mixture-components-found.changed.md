- **The summary of a mixture-process fit no longer depends on how a process factor is recorded.** The components
  were found as the factors between 0 and 1 only when all of those summed to 1, so a process factor recorded as 0
  and 1 hid them. For blends printed to three decimals `r_squared`, `df_model` and the overall F of
  `analyze_experiment` were then about zero, not about the mean (0.9998 on 9 df in place of 0.9944 on 8), with no
  warning. The components are now read from the region that the runs of a design from `generate_design` carry
  (`pi_region` of its `Expt`), and else are the factors between 0 and 1 that sum to 1 in every run. A warning names
  the ones taken when another set does as well. With such a process factor `analysis_type="model_selection"` now
  selects among models without an intercept (`y ~ -1 + x1 + x2 + x3 + ...`), as it did for one recorded as 0 and
  100, and for blends printed to three decimals `optimize_responses` without a `region` and the contour plot refuse
  the model as one of a blend, as they did for exact blends: the optimum they gave was no blend (its parts added up
  to 1.44). The coefficients are as before: on the coded scale where a process factor is recorded between 0 and 1,
  and in the factors' own units where it is not; `coding` in the result says which.
