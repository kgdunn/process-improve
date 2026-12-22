- **`GPA.consensus_share_`** is now `consensus_fraction_`, and `GPA.consensus_test` returns `consensus_fraction` and
  `null_fractions`: each holds a fraction, and now says so. `consensus_share_` still works, with a
  `DeprecationWarning`, and the result still carries `consensus_share` and `null_shares`; all three are removed in
  3.0 (#1736).
