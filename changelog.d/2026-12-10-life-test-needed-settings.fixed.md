- `accelerated_life_test_plan` keeps every setting the model needs. When a stress is used at the lowest level of
  its range, the quantile in use hardly depends on that stress's coefficient, so the search gave the one setting
  that estimates it almost no units, or moved it next to another setting; leaving it out or joining it then
  refused the plan as unable to estimate every coefficient. Such a setting now stays in the plan; one that was
  next to another setting moves to the far end of the stress's range, where it estimates the coefficient. A plan
  the search found before is unchanged (#1554).
