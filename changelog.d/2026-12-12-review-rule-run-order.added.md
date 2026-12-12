- **Second opinion: a review by rule takes a column of the run order.** A column can now be "The run order": each
  run's place in the order the runs were made. The runs are taken in that order, so a table sorted by its factors
  is still checked for a drift over time that could pass for a factor's effect. A column headed "Run order" is
  guessed as one when each row has a number of its own. A run order that starts again in each block is taken a
  block at a time. An empty cell, a cell that is no number, or two runs at one place is refused in a sentence that
  names the rows. In `process_improve.review.rules`, the role is `order`.
