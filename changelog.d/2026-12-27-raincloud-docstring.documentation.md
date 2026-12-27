- **The docstring of `raincloud` says how its cloud and its box are found**: a Gaussian kernel density with Silverman's
  bandwidth, which runs two bandwidths past the smallest and the largest value, and a box whose whiskers end at the last
  value within 1.5 interquartile ranges. It called the box the five-number summary and said nothing of the density
  (#1982).
