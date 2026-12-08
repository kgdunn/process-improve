- **`DesignRegion.is_empty` and `implied_bounds` leave out the settings between 0 and a factor's
  `min_when_used` (#1259).** `is_empty()` said False for a region whose only settings were in such a gap
  (`B` 0 or at least 30, with `1 <= B <= 20`, or with a curved limit such as `B * B <= 400`), and
  `implied_bounds()` gave ranges that reached into it (`B` from 10 where it could only be 30 or more).
  The linear constraints are now decided over each piece of the region, a factor left out or used at
  its minimum or above, by one mixed-integer linear program, count rules included; the piece it finds
  is checked by a linear program, which also gives the bounds exactly. Under count rules `is_empty()` is
  exact for linear constraints at any number of factors, where it searched a sample of the pieces above
  ten that could be left out (and took 2.4 s for twelve, now 0.01 s). A region the program cannot settle
  in 5 s, or one that uses a counted factor only within about 1e-6 of its range above zero, is judged as
  before.
