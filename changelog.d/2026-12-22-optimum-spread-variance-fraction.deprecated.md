- **`optimum_spread(variance_share=...)`** is now `variance_fraction`, the name for what it holds: a fraction of the
  variance in the total. The former name still works as a keyword, with a `DeprecationWarning`, and is removed in
  3.0. A call that passes the value by position needs no change (#1736).
