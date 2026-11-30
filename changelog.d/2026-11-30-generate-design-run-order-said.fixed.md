- **The `generate_design` tool says that its rows are already in run order.** The tool returned the runs in the
  randomized order to make them, with `run_order` beside them, and its description did not say which was which.
  An assistant given the tool read `run_order` as an order still to apply, and shuffled the runs a second time: a
  valid random order, but not the one the seed gives, and the sheet no longer matched the design the library
  held. The description now says the rows are used as they are listed, and that `run_order` is each row's place
  in the standard order. The `doe-designer` skill's worked example said to order the rows by `run_order`, and
  is corrected.
