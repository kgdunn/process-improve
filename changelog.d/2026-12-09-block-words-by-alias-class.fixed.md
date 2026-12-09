- Splitting a fractional factorial into blocks scores one word of each alias class instead of every word.
  Words of one class split the runs alike, so each set of blocks was scored many times, and in larger
  fractions the search ran past its limit and kept only the longest words. Eleven factors in 64 runs and
  16 blocks now confound 15 two-factor interactions with blocks, in 12 block contrasts, where they
  confounded 19, in 14 contrasts (13 factors: 23 in 12 contrasts, was 26 in 15). The search is 7 to 80 times
  faster on 16- and 32-run fractions of 12 to 15 factors in 4 blocks (12 factors in 16 runs: 0.1 s, was 7 s);
  in 2 blocks it takes as long as before. ([#1593](https://github.com/kgdunn/process-improve/issues/1593))
