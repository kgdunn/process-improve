- **A definitive screening design with two-level categorical factors is blocked by its fold-over pairs** (#1599), as
  one of numeric factors is. It was split by the general exchange, which could leave a block correlated with a fake
  factor (|r| = 0.88 for 5 numeric and 1 categorical factor in 18 runs, seeds 5 and 10), so a difference between
  blocks entered the error estimate the fake factors give. Each block is now orthogonal to every fake factor and to
  every main effect, the categorical ones included: the center runs, and a pair of the ORTH-augment method, go to a
  block in sets that cancel in every categorical column. Without `n_center_points`, a pair of center runs, its
  categorical factors at opposite levels, is added for each block the squares need one in to be estimable beside
  the blocks; 2 blocks of that 18-run design need none, 5 blocks need one pair. A design with one numeric factor is
  still split by the exchange (#1631).
