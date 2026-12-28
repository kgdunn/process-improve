- **`augment_design` no longer takes a design's levels to be -1 and +1.** `"add_runs_optimal"` and
  `"add_runs_space_filling"` added runs at -1 to a design at 0 and 1, outside its ranges and with nothing said; they
  now refuse a design in which no factor has a level below 0, and the message says how to code it or to give the
  ranges in `region`. A `"semifold"` of a design at -2 and +2 added no runs, as it looked for runs at exactly -1; it
  now repeats the low half at the high level. A design coded -1 and +1 gets the runs it got before.
