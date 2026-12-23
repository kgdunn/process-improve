- **A recipe's `and`, `or` and `not` take conditions only.** Pandas combines integers bit by bit, so the filter
  `t > 1 and status` kept the rows with status 1 and 3 and dropped 2, kept all three when the column was stored as
  floats, and `not status` gave `-status - 1`. A side that is not true or false on each row is now refused, in the
  steps `FilterRows` and `AddColumn`, with what to write: `(status > 0)`. This holds for `&`, `|` and `~` too.
  Where `&`, `|` or `~` binds before a comparison, the message writes out what was most likely meant:
  `status & t > 1` is told `(status > 0) & (t > 1)`, and `t == 1 | 2` is told `(t == 1) | (t == 2)`.
- **A recipe's expression may be typed over several lines**, with tabs or no-break spaces in it, as a formula may.
