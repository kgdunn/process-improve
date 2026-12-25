- **`FPCA(degree=0)` fits curves that are constant between knots.** It failed with "min() iterable argument is empty". A
  `degree` or a `penalty_order` below 0 is refused with its name and its range (#1986).
