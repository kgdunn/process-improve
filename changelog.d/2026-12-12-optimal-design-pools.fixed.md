- **More of the optimal-design searches pick the same design on every processor.** Where a search scores
  only a pool of the most promising swaps, or keeps the best of several starts or trades, a value that tied
  to within rounding could fall on either side of the cut, so the processor's linear-algebra kernel decided
  which one it kept. The pools of the E-, K- and G-optimal searches, the K-optimal estimate of a swap when the
  extreme eigenvalue repeats, and the best-of loops of the blocked, mixture, split-plot, covariate and
  alias-optimal searches now keep the first of values that tie to within a relative 1e-9. The designs
  measured on four kernels did not change. (#1169)
