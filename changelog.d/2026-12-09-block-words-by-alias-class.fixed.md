- Splitting a fractional factorial into blocks scores one word of each alias class instead of every word.
  Words of one class split the runs alike, so each set of blocks was scored many times, and in larger
  fractions the search ran past its limit and kept only the longest words. Eleven factors in 64 runs and
  16 blocks now confound 12 two-factor interactions with blocks where they confounded 14 (13 factors: 12,
  was 15), and the search is 10 to 100 times faster on 16- and 32-run fractions of 10 or more factors
  (12 factors in 16 runs and 4 blocks: 0.2 s, was 8 s). ([#1593](https://github.com/kgdunn/process-improve/issues/1593))
