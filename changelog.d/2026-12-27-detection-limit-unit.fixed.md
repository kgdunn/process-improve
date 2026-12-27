- **A detection limit in another unit than the data now gives a warning.** `classify_zero_states` and `apply_transform`
  give a `SpecificationWarning` that names each compound with detected values below its limit in `lod`. With values from
  0.2 to 4.0 and a limit of 50, `apply_transform` put the non-detect at log10(25) = 1.40, above every detected value,
  and said nothing (#1983).
