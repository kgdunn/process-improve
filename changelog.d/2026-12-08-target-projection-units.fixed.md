- `target_projection` and `selectivity_ratio` no longer refuse data in small units. Without scaling, a
  response in units of 1e-9 was refused as "not predicted by X", and X in units of 1e-5 as having "~0
  variance". The first check now reads the response's R²Y, which has no units, and the second compares
  the scores with the size rounding in `X @ w` could give them (#1149).
