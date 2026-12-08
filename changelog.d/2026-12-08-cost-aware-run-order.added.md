- `cost_aware_run_order(design, change_cost, budget)` orders a design's runs within a budget for changing
  the levels of costly factors. The runs between two changes of a factor share an error, so the order is
  scored by the information of the model's terms under those shared errors, with the cost as a limit. It
  returns the order, a `<factor>_stretch` column for each costly factor to analyse it with, the cost and the
  number of changes. A budget below the cost of the cheapest order is refused with that cost (#1372).
