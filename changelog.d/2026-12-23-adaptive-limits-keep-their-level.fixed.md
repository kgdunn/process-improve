- **The limits of `AdaptivePCA` and `AdaptivePLS` keep their level on a process that does not
  change.** The models learned only from the observations within their own limits, so the center,
  the spread and the rolling SPE limit were each estimated from data with the tail cut off, and
  every limit was lower than the one before. With the default settings, 300 training rows and 8
  columns, 33% to 38% of the later observations of an unchanged process were beyond the 95% SPE
  limit; now 5% to 6% are. More are with `adaptive_spe_limit=False`, and with an `AdaptivePLS` that has
  a component the response does not determine (8% when the response follows one of two factors). An observation is now learned from up to limits at the level
  `1 - (1 - conf_level) / 50` (99.9% for the default 95%), so an `update()` can return `in_control=False` together with `updated=True`.
