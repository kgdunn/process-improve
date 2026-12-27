- **`analyze_omars` gives the same answer in the factors' own units as in coded ones.** A factor of two levels such as
  1.2 and 1.4 was taken for one with a middle level, because its coding misses -1 or +1 by a last digit. Its square,
  which is rounding, then joined the second-order terms: for a 2^4 the overall test had 7 degrees of freedom in place of
  6, and the search could pick the square. The levels are now read to rounding.
- **A simulated second-order p-value of `analyze_omars` is never 0.** It is (b + 1) / (m + 1), with b of the m = 100,000
  analyses of noise as extreme, so the least is 0.00001.
