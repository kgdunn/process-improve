- The `"desirability_contour"` plot of an `optimize_responses` result weighs each response by the
  `response_importance` the optimizer used, so its composite desirability agrees with the
  optimizer's. A `hold_values` entry that is not a finite number is refused.
